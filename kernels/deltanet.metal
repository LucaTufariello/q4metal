#include "common.metal"

struct DeltaNetParams {
    uint n_tok;
    uint head_dim;      // 128
    uint num_k_heads;   // 16
    uint num_v_heads;   // 32
    uint conv_channels; // 8192 (q=2048, k=2048, v=4096)
    uint qkvz_stride;   // 12288 (8192 + 4096)
    uint conv_kernel;   // 4
    uint save_all_slots;// 1 during MTP verify (B <= 4), 0 during single-step/prefill
    uint out_slots[4];  // destination ring slots for t = 0..3 when save_all_slots == 1, or out_slots[0] for final
    uint slot_conv_stride_floats;   // stride between slots in conv buffer (in floats)
    uint slot_state_stride_floats;  // stride between slots in state buffer (in floats)
    float eps;          // 1e-6f
};

// ============================================================================
// 1. Causal Depthwise Conv1D (k=4, 8192 channels) + SiLU + multi-slot state save
// Grid: (ceil(conv_channels / 256), 1, 1), Threadgroup: (256, 1, 1).
// ============================================================================
kernel void deltanet_conv1d_silu(
    device const float*     qkvz           [[buffer(0)]],
    device const float*     conv_w         [[buffer(1)]],
    device const float*     conv_state_in  [[buffer(2)]],
    device float*           conv_state_all [[buffer(3)]],
    device float*           qkv_conv_out   [[buffer(4)]],
    constant DeltaNetParams& p             [[buffer(5)]],
    uint c                                 [[thread_position_in_grid]]) {
    if (c >= p.conv_channels) return;

    const float w0 = conv_w[ulong(c) * 4 + 0];
    const float w1 = conv_w[ulong(c) * 4 + 1];
    const float w2 = conv_w[ulong(c) * 4 + 2];
    const float w3 = conv_w[ulong(c) * 4 + 3];

    float h0 = conv_state_in[0 * p.conv_channels + c];
    float h1 = conv_state_in[1 * p.conv_channels + c];
    float h2 = conv_state_in[2 * p.conv_channels + c];

    for (uint t = 0; t < p.n_tok; ++t) {
        const float x = qkvz[ulong(t) * p.qkvz_stride + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv_conv_out[ulong(t) * p.conv_channels + c] = silu_f32(y);

        h0 = h1;
        h1 = h2;
        h2 = x;

        if (p.save_all_slots && t < 4) {
            device float* dst = conv_state_all + ulong(p.out_slots[t]) * p.slot_conv_stride_floats;
            dst[0 * p.conv_channels + c] = h0;
            dst[1 * p.conv_channels + c] = h1;
            dst[2 * p.conv_channels + c] = h2;
        }
    }

    if (!p.save_all_slots) {
        device float* dst = conv_state_all + ulong(p.out_slots[0]) * p.slot_conv_stride_floats;
        dst[0 * p.conv_channels + c] = h0;
        dst[1 * p.conv_channels + c] = h1;
        dst[2 * p.conv_channels + c] = h2;
    }
}

// ============================================================================
// 2. Per-head L2 normalization for Q (16 heads x 128) and K (16 heads x 128)
// ============================================================================
kernel void deltanet_qk_l2norm(
    device float*           qkv_conv  [[buffer(0)]],
    constant DeltaNetParams& p        [[buffer(1)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const uint head = tgid.x;
    const uint tok = tgid.y;
    if (head >= 2 * p.num_k_heads || tok >= p.n_tok) return;

    device float4* ptr = reinterpret_cast<device float4*>(
        qkv_conv + ulong(tok) * p.conv_channels + ulong(head) * p.head_dim);
    float4 v = ptr[lane];
    float sum_sq = simd_sum(dot(v, v));
    float inv_norm = rsqrt(max(sum_sq, p.eps * p.eps));
    ptr[lane] = v * inv_norm;
}

// ============================================================================
// 3. Beta = sigmoid(ba[0..31]), Log-Decay gate g = ssm_a * softplus(ba[32..63] + dt_bias) <= 0
// ============================================================================
kernel void deltanet_beta_gate(
    device const float*     ba       [[buffer(0)]],
    device const float*     ssm_a    [[buffer(1)]],
    device const float*     dt_bias  [[buffer(2)]],
    device float*           beta_out [[buffer(3)]],
    device float*           gate_out [[buffer(4)]],
    constant DeltaNetParams& p       [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]) {
    const uint h = gid.x;
    const uint tok = gid.y;
    if (h >= p.num_v_heads || tok >= p.n_tok) return;

    const float b_raw = ba[ulong(tok) * (2 * p.num_v_heads) + h];
    const float a_raw = ba[ulong(tok) * (2 * p.num_v_heads) + p.num_v_heads + h];
    beta_out[ulong(tok) * p.num_v_heads + h] = sigmoid_f32(b_raw);
    gate_out[ulong(tok) * p.num_v_heads + h] = ssm_a[h] * softplus_f32(a_raw + dt_bias[h]);
}

// ============================================================================
// 4a. DECODE / SHORT-BATCH Register-Resident DeltaNet Recurrence (2 rows/SG!)
// Grid: (head_dim / 8 = 16, num_v_heads = 32, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void deltanet_recurrence_fused(
    device const float*     qkv_conv    [[buffer(0)]],
    device const float*     beta_in     [[buffer(1)]],
    device const float*     gate_in     [[buffer(2)]],  // log-decay g <= 0
    device const float*     state_in    [[buffer(3)]],
    device float*           state_all   [[buffer(4)]],
    device float*           attn_out    [[buffer(5)]],
    constant DeltaNetParams& p          [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint j0 = (tgid.x * 4 + sgid) * 2;
    const uint h  = tgid.y;
    if (j0 >= p.head_dim || h >= p.num_v_heads) return;

    const uint hk = h % p.num_k_heads;
    const uint row0_off = (h * p.head_dim + j0) * p.head_dim;
    const uint row1_off = row0_off + p.head_dim;
    const float q_scale = rsqrt(float(p.head_dim));

    float4 m0 = reinterpret_cast<device const float4*>(state_in + row0_off)[lane];
    float4 m1 = reinterpret_cast<device const float4*>(state_in + row1_off)[lane];

    const uint q_base_off = hk * p.head_dim;
    const uint k_base_off = p.num_k_heads * p.head_dim + hk * p.head_dim;
    const uint v_base_off = 2 * p.num_k_heads * p.head_dim + h * p.head_dim;

    for (uint t = 0; t < p.n_tok; ++t) {
        const ulong t_off = ulong(t) * p.conv_channels;
        float4 q_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + q_base_off)[lane];
        float4 k_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + k_base_off)[lane];
        const float v0 = qkv_conv[t_off + v_base_off + j0];
        const float v1 = qkv_conv[t_off + v_base_off + j0 + 1];
        const float beta  = beta_in[ulong(t) * p.num_v_heads + h];
        const float decay = exp(gate_in[ulong(t) * p.num_v_heads + h]);

        m0 *= decay;
        m1 *= decay;

        float d0 = (v0 - simd_sum(dot(m0, k_vec))) * beta;
        float d1 = (v1 - simd_sum(dot(m1, k_vec))) * beta;

        m0 = fma(k_vec, d0, m0);
        m1 = fma(k_vec, d1, m1);

        float o0 = simd_sum(dot(m0, q_vec)) * q_scale;
        float o1 = simd_sum(dot(m1, q_vec)) * q_scale;
        if (lane == 0) {
            const ulong out_base = (ulong(t) * p.num_v_heads + h) * p.head_dim + j0;
            attn_out[out_base]     = o0;
            attn_out[out_base + 1] = o1;
        }

        if (p.save_all_slots && t < 4) {
            device float* dst0 = state_all + ulong(p.out_slots[t]) * p.slot_state_stride_floats + row0_off;
            reinterpret_cast<device float4*>(dst0)[lane] = m0;
            reinterpret_cast<device float4*>(dst0 + p.head_dim)[lane] = m1;
        }
    }

    if (!p.save_all_slots) {
        device float* dst0 = state_all + ulong(p.out_slots[0]) * p.slot_state_stride_floats + row0_off;
        reinterpret_cast<device float4*>(dst0)[lane] = m0;
        reinterpret_cast<device float4*>(dst0 + p.head_dim)[lane] = m1;
    }
}

// ============================================================================
// 4a-prefill. PREFILL Register-Resident DeltaNet Recurrence (8 rows/SG!)
//    4x fewer q/k/beta/exp loads, coalesced float4 v loads & o stores, and 8
//    independent simd_sum streams hiding butterfly latency! Bit-exact to 4a.
// Grid: (head_dim / 32 = 4, num_v_heads = 32, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void deltanet_recurrence_prefill(
    device const float*     qkv_conv    [[buffer(0)]],
    device const float*     beta_in     [[buffer(1)]],
    device const float*     gate_in     [[buffer(2)]],
    device const float*     state_in    [[buffer(3)]],
    device float*           state_all   [[buffer(4)]],
    device float*           attn_out    [[buffer(5)]],
    constant DeltaNetParams& p          [[buffer(6)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint j0 = (tgid.x * 4 + sgid) * 8;
    const uint h  = tgid.y;
    if (j0 >= p.head_dim || h >= p.num_v_heads) return;

    const uint hk = h % p.num_k_heads;
    const uint row0_off = (h * p.head_dim + j0) * p.head_dim;
    const float q_scale = rsqrt(float(p.head_dim));

    device const float* st_base = state_in + row0_off;
    float4 m0 = reinterpret_cast<device const float4*>(st_base + 0 * p.head_dim)[lane];
    float4 m1 = reinterpret_cast<device const float4*>(st_base + 1 * p.head_dim)[lane];
    float4 m2 = reinterpret_cast<device const float4*>(st_base + 2 * p.head_dim)[lane];
    float4 m3 = reinterpret_cast<device const float4*>(st_base + 3 * p.head_dim)[lane];
    float4 m4 = reinterpret_cast<device const float4*>(st_base + 4 * p.head_dim)[lane];
    float4 m5 = reinterpret_cast<device const float4*>(st_base + 5 * p.head_dim)[lane];
    float4 m6 = reinterpret_cast<device const float4*>(st_base + 6 * p.head_dim)[lane];
    float4 m7 = reinterpret_cast<device const float4*>(st_base + 7 * p.head_dim)[lane];

    const uint q_base_off = hk * p.head_dim;
    const uint k_base_off = p.num_k_heads * p.head_dim + hk * p.head_dim;
    const uint v_base_off = 2 * p.num_k_heads * p.head_dim + h * p.head_dim + j0;

    for (uint t = 0; t < p.n_tok; ++t) {
        const ulong t_off = ulong(t) * p.conv_channels;
        const float4 q_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + q_base_off)[lane];
        const float4 k_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + k_base_off)[lane];
        const float4 v_lo  = reinterpret_cast<device const float4*>(qkv_conv + t_off + v_base_off)[0];
        const float4 v_hi  = reinterpret_cast<device const float4*>(qkv_conv + t_off + v_base_off)[1];
        const float beta   = beta_in[ulong(t) * p.num_v_heads + h];
        const float decay  = exp(gate_in[ulong(t) * p.num_v_heads + h]);

        m0 *= decay; m1 *= decay; m2 *= decay; m3 *= decay;
        m4 *= decay; m5 *= decay; m6 *= decay; m7 *= decay;

        float d0 = (v_lo.x - simd_sum(dot(m0, k_vec))) * beta;
        float d1 = (v_lo.y - simd_sum(dot(m1, k_vec))) * beta;
        float d2 = (v_lo.z - simd_sum(dot(m2, k_vec))) * beta;
        float d3 = (v_lo.w - simd_sum(dot(m3, k_vec))) * beta;
        float d4 = (v_hi.x - simd_sum(dot(m4, k_vec))) * beta;
        float d5 = (v_hi.y - simd_sum(dot(m5, k_vec))) * beta;
        float d6 = (v_hi.z - simd_sum(dot(m6, k_vec))) * beta;
        float d7 = (v_hi.w - simd_sum(dot(m7, k_vec))) * beta;

        m0 = fma(k_vec, d0, m0);
        m1 = fma(k_vec, d1, m1);
        m2 = fma(k_vec, d2, m2);
        m3 = fma(k_vec, d3, m3);
        m4 = fma(k_vec, d4, m4);
        m5 = fma(k_vec, d5, m5);
        m6 = fma(k_vec, d6, m6);
        m7 = fma(k_vec, d7, m7);

        float o0 = simd_sum(dot(m0, q_vec)) * q_scale;
        float o1 = simd_sum(dot(m1, q_vec)) * q_scale;
        float o2 = simd_sum(dot(m2, q_vec)) * q_scale;
        float o3 = simd_sum(dot(m3, q_vec)) * q_scale;
        float o4 = simd_sum(dot(m4, q_vec)) * q_scale;
        float o5 = simd_sum(dot(m5, q_vec)) * q_scale;
        float o6 = simd_sum(dot(m6, q_vec)) * q_scale;
        float o7 = simd_sum(dot(m7, q_vec)) * q_scale;

        if (lane == 0) {
            device float4* od = reinterpret_cast<device float4*>(
                attn_out + (ulong(t) * p.num_v_heads + h) * p.head_dim + j0);
            od[0] = float4(o0, o1, o2, o3);
            od[1] = float4(o4, o5, o6, o7);
        }
    }

    device float* dst0 = state_all + ulong(p.out_slots[0]) * p.slot_state_stride_floats + row0_off;
    reinterpret_cast<device float4*>(dst0 + 0 * p.head_dim)[lane] = m0;
    reinterpret_cast<device float4*>(dst0 + 1 * p.head_dim)[lane] = m1;
    reinterpret_cast<device float4*>(dst0 + 2 * p.head_dim)[lane] = m2;
    reinterpret_cast<device float4*>(dst0 + 3 * p.head_dim)[lane] = m3;
    reinterpret_cast<device float4*>(dst0 + 4 * p.head_dim)[lane] = m4;
    reinterpret_cast<device float4*>(dst0 + 5 * p.head_dim)[lane] = m5;
    reinterpret_cast<device float4*>(dst0 + 6 * p.head_dim)[lane] = m6;
    reinterpret_cast<device float4*>(dst0 + 7 * p.head_dim)[lane] = m7;
}

// ============================================================================
// 4b. PREFILL CHUNKED WY DELTANET (C = 32, 100% FP32 Hardware simdgroup_matrix!)
//     Mathematically IDENTICAL to the serial recurrence, but replaces 512 serial
//     dependent steps with ONLY 16 parallel MMA chunks (~4-5x faster on M1 Pro!).
//
// Kernel 1: deltanet_chunk_prep
//   Parallel across ALL (n_chunks, num_v_heads = 32)!
//   Computes per-chunk cumulative decay G, lower-triangular L and P, exact
//   T = L^{-1}, U = T @ (beta*V), W = T @ (beta*exp(G)*K), K_s, Q_s, exp(G_end).
// Grid: (n_chunks, num_v_heads = 32, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void deltanet_chunk_prep(
    device const float*     qkv_conv [[buffer(0)]],  // [n_tok, 8192]
    device const float*     beta_in  [[buffer(1)]],  // [n_tok, 32]
    device const float*     gate_in  [[buffer(2)]],  // [n_tok, 32] (log-decay g <= 0)
    device float*           U_out    [[buffer(3)]],  // [32, n_chunks * 32, 128]
    device float*           W_out    [[buffer(4)]],  // [32, n_chunks * 32, 128]
    device float*           Ks_out   [[buffer(5)]],  // [32, n_chunks * 32, 128]
    device float*           Qs_out   [[buffer(6)]],  // [32, n_chunks * 32, 128]
    device float*           P_out    [[buffer(7)]],  // [32, n_chunks, 32, 32]
    device float*           gend_out [[buffer(8)]],  // [32, n_chunks]
    constant DeltaNetParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint c = tgid.x;
    const uint h = tgid.y;
    const uint n_chunks = (p.n_tok + 31u) / 32u;
    if (c >= n_chunks || h >= p.num_v_heads) return;

    const uint tid = sgid * 32 + lane;
    const uint t0 = c * 32u;
    const uint len = min(32u, p.n_tok - t0);
    const uint hk = h % p.num_k_heads;
    const float q_scale = rsqrt(float(p.head_dim));

    const uint q_off = hk * p.head_dim;
    const uint k_off = p.num_k_heads * p.head_dim + hk * p.head_dim;
    const uint v_off = 2 * p.num_k_heads * p.head_dim + h * p.head_dim;

    threadgroup float sG[32];
    threadgroup float sBeta[32];
    threadgroup float sL[32 * 32];  // 4 KB
    threadgroup float sT[32 * 32];  // 4 KB
    threadgroup float sP[32 * 32];  // 4 KB -> 12.25 KB total!

    // 1. Cumulative log-decay G[0..len-1] and beta[0..len-1]
    if (tid == 0) {
        float g_acc = 0.0f;
        for (uint t = 0; t < 32; ++t) {
            if (t < len) {
                g_acc += gate_in[ulong(t0 + t) * p.num_v_heads + h];
                sG[t] = g_acc;
                sBeta[t] = beta_in[ulong(t0 + t) * p.num_v_heads + h];
            } else {
                sG[t] = g_acc;
                sBeta[t] = 0.0f;
            }
        }
        gend_out[ulong(h) * n_chunks + c] = exp(sG[len - 1]);
    }
    for (uint i = tid; i < 1024; i += 128) {
        sL[i] = 0.0f;
        sP[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = sG[len - 1];
    const ulong chunk_stride = ulong(n_chunks) * 32u;
    const ulong head_row_base = (ulong(h) * chunk_stride + t0) * p.head_dim;

    // 2. Build lower-triangular L and P, and write K_s & Q_s!
    for (uint t = sgid; t < 32; t += 4) {
        device float4* ks_dst = reinterpret_cast<device float4*>(Ks_out + head_row_base + ulong(t) * p.head_dim);
        device float4* qs_dst = reinterpret_cast<device float4*>(Qs_out + head_row_base + ulong(t) * p.head_dim);
        if (t >= len) {
            ks_dst[lane] = float4(0.0f);
            qs_dst[lane] = float4(0.0f);
            continue;
        }
        const ulong t_off = ulong(t0 + t) * p.conv_channels;
        float4 qt = reinterpret_cast<device const float4*>(qkv_conv + t_off + q_off)[lane];
        float4 kt = reinterpret_cast<device const float4*>(qkv_conv + t_off + k_off)[lane];

        ks_dst[lane] = kt * exp(g_end - sG[t]);
        qs_dst[lane] = qt * (exp(sG[t]) * q_scale);

        const float gt = sG[t];
        const float bt = sBeta[t];
        for (uint r = 0; r <= t; ++r) {
            const ulong r_off = ulong(t0 + r) * p.conv_channels;
            float4 kr = reinterpret_cast<device const float4*>(qkv_conv + r_off + k_off)[lane];
            float d_qk = simd_sum(dot(qt, kr));
            float decay_tr = exp(gt - sG[r]);
            if (lane == 0) sP[t * 32 + r] = d_qk * decay_tr * q_scale;
            if (r < t) {
                float d_kk = simd_sum(dot(kt, kr));
                if (lane == 0) sL[t * 32 + r] = bt * decay_tr * d_kk;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store P [32, 32] to P_out[h, c]
    device float* p_dst = P_out + (ulong(h) * n_chunks + c) * 1024u;
    for (uint i = tid; i < 1024; i += 128) p_dst[i] = sP[i];

    // 3. Invert unit lower-triangular L -> T = L^{-1} (32 columns in parallel on SG 0!)
    if (sgid == 0) {
        const uint col = lane;
        for (uint row = 0; row < 32; ++row) sT[row * 32 + col] = (row == col) ? 1.0f : 0.0f;
        for (uint row = col + 1; row < len; ++row) {
            float acc = 0.0f;
            for (uint m = col; m < row; ++m) {
                acc = fma(sL[row * 32 + m], sT[m * 32 + col], acc);
            }
            sT[row * 32 + col] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Compute U = T @ (beta * V) and W = T @ (beta * exp(G) * K)
    for (uint t = sgid; t < 32; t += 4) {
        device float4* u_dst = reinterpret_cast<device float4*>(U_out + head_row_base + ulong(t) * p.head_dim);
        device float4* w_dst = reinterpret_cast<device float4*>(W_out + head_row_base + ulong(t) * p.head_dim);
        if (t >= len) {
            u_dst[lane] = float4(0.0f);
            w_dst[lane] = float4(0.0f);
            continue;
        }
        float4 u_acc = float4(0.0f);
        float4 w_acc = float4(0.0f);
        for (uint r = 0; r <= t; ++r) {
            const float tr = sT[t * 32 + r] * sBeta[r];
            const ulong r_off = ulong(t0 + r) * p.conv_channels;
            float4 vr = reinterpret_cast<device const float4*>(qkv_conv + r_off + v_off)[lane];
            float4 kr = reinterpret_cast<device const float4*>(qkv_conv + r_off + k_off)[lane];
            u_acc = fma(vr, tr, u_acc);
            w_acc = fma(kr, tr * exp(sG[r]), w_acc);
        }
        u_dst[lane] = u_acc;
        w_dst[lane] = w_acc;
    }
}

// ============================================================================
// Kernel 2: deltanet_chunk_recur
//   State M[h][j0..j0+31, 0..127] lives in threadgroup SRAM (16.9 KB) across ALL
//   16 chunks! Uses hardware FP32 simdgroup_float8x8 MMA for D, O, and M updates!
// Grid: (4, num_v_heads = 32, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void deltanet_chunk_recur(
    device const float*     U_in      [[buffer(0)]],  // [32, n_chunks*32, 128]
    device const float*     W_in      [[buffer(1)]],  // [32, n_chunks*32, 128]
    device const float*     Ks_in     [[buffer(2)]],  // [32, n_chunks*32, 128]
    device const float*     Qs_in     [[buffer(3)]],  // [32, n_chunks*32, 128]
    device const float*     P_in      [[buffer(4)]],  // [32, n_chunks, 32, 32]
    device const float*     gend_in   [[buffer(5)]],  // [32, n_chunks]
    device const float*     state_in  [[buffer(6)]],  // [32, 128, 128]
    device float*           state_all [[buffer(7)]],  // base of this layer's state slots
    device float*           attn_out  [[buffer(8)]],  // [n_tok, 32, 128]
    constant DeltaNetParams& p        [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    const uint j0 = tgid.x * 32u;
    const uint h  = tgid.y;
    if (j0 >= p.head_dim || h >= p.num_v_heads) return;

    const uint tid = sgid * 32 + lane;  // 0..127
    const uint n_chunks = (p.n_tok + 31u) / 32u;
    const ulong chunk_stride = ulong(n_chunks) * 32u;

    // Threadgroup memory: sM (16.9 KB) + sD (4.6 KB) + sTmp (4.6 KB) = 26.1 KB!
    threadgroup float sM[32 * 132];
    threadgroup float sD[32 * 36];
    threadgroup float sTmp[32 * 36];

    // 1. Load M_sub [32 rows, 128 cols] into threadgroup SRAM ONCE
    const ulong m_global_off = (ulong(h) * p.head_dim + j0) * p.head_dim;
    for (uint r = sgid; r < 32; r += 4) {
        device const float4* src = reinterpret_cast<device const float4*>(state_in + m_global_off + ulong(r) * p.head_dim);
        reinterpret_cast<threadgroup float4*>(sM + r * 132)[lane] = src[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SIMDgroups arranged 2x2 over [32, 32]: each SG owns 16x16 = 2x2 tiles!
    const uint sg_r = (sgid >> 1) * 16;  // 0 or 16
    const uint sg_c = (sgid &  1) * 16;  // 0 or 16
    const uint l_row = tid >> 2;         // 0..31 (4 threads per 32-elem row -> 8 floats/thread = 2 float4s!)
    const uint l_col = (tid & 3) * 8;    // 0, 8, 16, 24

    for (uint c = 0; c < n_chunks; ++c) {
        const uint t0 = c * 32u;
        const uint len = min(32u, p.n_tok - t0);
        const ulong base_row = (ulong(h) * chunk_stride + t0) * p.head_dim;
        const float decay_end = gend_in[ulong(h) * n_chunks + c];

        // ----------------------------------------------------------------
        // Step A: D_sub [32 tok, 32 rows] = U_sub - W @ M_sub^T
        // ----------------------------------------------------------------
        simdgroup_float8x8 acc[2][2];
        acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0; k0 < 128; k0 += 32) {
            // Load W[t0..t0+31, k0..k0+31] into sTmp[32, 36]
            device const float4* wv = reinterpret_cast<device const float4*>(W_in + base_row + ulong(l_row) * p.head_dim + k0 + l_col);
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sTmp + l_row * 36 + l_col);
            dst[0] = wv[0]; dst[1] = wv[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mW0, mW1, mM0, mM1;
                simdgroup_load(mW0, sTmp + (sg_r + 0) * 36 + kk, 36);
                simdgroup_load(mW1, sTmp + (sg_r + 8) * 36 + kk, 36);
                simdgroup_load(mM0, sM + (sg_c + 0) * 132 + k0 + kk, 132, ulong2(0, 0), true);
                simdgroup_load(mM1, sM + (sg_c + 8) * 132 + k0 + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], mW0, mM0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], mW0, mM1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], mW1, mM0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], mW1, mM1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store W @ M_sub^T into sD, then sD = U_sub - sD (zeroing t >= len!)
        simdgroup_store(acc[0][0], sD + (sg_r + 0) * 36 + (sg_c + 0), 36);
        simdgroup_store(acc[0][1], sD + (sg_r + 0) * 36 + (sg_c + 8), 36);
        simdgroup_store(acc[1][0], sD + (sg_r + 8) * 36 + (sg_c + 0), 36);
        simdgroup_store(acc[1][1], sD + (sg_r + 8) * 36 + (sg_c + 8), 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup float4* dptr = reinterpret_cast<threadgroup float4*>(sD + l_row * 36 + l_col);
            if (l_row < len) {
                device const float4* uv = reinterpret_cast<device const float4*>(U_in + base_row + ulong(l_row) * p.head_dim + j0 + l_col);
                dptr[0] = uv[0] - dptr[0];
                dptr[1] = uv[1] - dptr[1];
            } else {
                dptr[0] = float4(0.0f);
                dptr[1] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ----------------------------------------------------------------
        // Step B: O_sub [32 tok, 32 rows] = P @ D_sub + Q_s @ M_sub^T
        // ----------------------------------------------------------------
        acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // B1: P [32, 32] @ D_sub [32, 32]
        {
            device const float4* pv = reinterpret_cast<device const float4*>(P_in + (ulong(h) * n_chunks + c) * 1024u + l_row * 32 + l_col);
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sTmp + l_row * 36 + l_col);
            dst[0] = pv[0]; dst[1] = pv[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mP0, mP1, mD0, mD1;
                simdgroup_load(mP0, sTmp + (sg_r + 0) * 36 + kk, 36);
                simdgroup_load(mP1, sTmp + (sg_r + 8) * 36 + kk, 36);
                simdgroup_load(mD0, sD   + kk * 36 + (sg_c + 0), 36);
                simdgroup_load(mD1, sD   + kk * 36 + (sg_c + 8), 36);
                simdgroup_multiply_accumulate(acc[0][0], mP0, mD0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], mP0, mD1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], mP1, mD0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], mP1, mD1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // B2: + Q_s [32, 128] @ M_sub^T [128, 32]
        for (uint k0 = 0; k0 < 128; k0 += 32) {
            device const float4* qv = reinterpret_cast<device const float4*>(Qs_in + base_row + ulong(l_row) * p.head_dim + k0 + l_col);
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sTmp + l_row * 36 + l_col);
            dst[0] = qv[0]; dst[1] = qv[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mQ0, mQ1, mM0, mM1;
                simdgroup_load(mQ0, sTmp + (sg_r + 0) * 36 + kk, 36);
                simdgroup_load(mQ1, sTmp + (sg_r + 8) * 36 + kk, 36);
                simdgroup_load(mM0, sM + (sg_c + 0) * 132 + k0 + kk, 132, ulong2(0, 0), true);
                simdgroup_load(mM1, sM + (sg_c + 8) * 132 + k0 + kk, 132, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], mQ0, mM0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], mQ0, mM1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], mQ1, mM0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], mQ1, mM1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store O_sub via sTmp -> attn_out[(t0 + l_row) * 4096 + h * 128 + j0]
        simdgroup_store(acc[0][0], sTmp + (sg_r + 0) * 36 + (sg_c + 0), 36);
        simdgroup_store(acc[0][1], sTmp + (sg_r + 0) * 36 + (sg_c + 8), 36);
        simdgroup_store(acc[1][0], sTmp + (sg_r + 8) * 36 + (sg_c + 0), 36);
        simdgroup_store(acc[1][1], sTmp + (sg_r + 8) * 36 + (sg_c + 8), 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (l_row < len) {
            threadgroup const float4* src = reinterpret_cast<threadgroup const float4*>(sTmp + l_row * 36 + l_col);
            device float4* od = reinterpret_cast<device float4*>(
                attn_out + (ulong(t0 + l_row) * p.num_v_heads + h) * p.head_dim + j0 + l_col);
            od[0] = src[0]; od[1] = src[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ----------------------------------------------------------------
        // Step C: M_sub [32 rows, 128] = decay_end * M_sub + D_sub^T @ K_s
        // ----------------------------------------------------------------
        for (uint k0 = 0; k0 < 128; k0 += 32) {
            device const float4* kv = reinterpret_cast<device const float4*>(Ks_in + base_row + ulong(l_row) * p.head_dim + k0 + l_col);
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sTmp + l_row * 36 + l_col);
            dst[0] = kv[0]; dst[1] = kv[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 mDt0, mDt1, mK0, mK1;
                simdgroup_load(mDt0, sD   + kk * 36 + (sg_r + 0), 36, ulong2(0, 0), true);
                simdgroup_load(mDt1, sD   + kk * 36 + (sg_r + 8), 36, ulong2(0, 0), true);
                simdgroup_load(mK0,  sTmp + kk * 36 + (sg_c + 0), 36);
                simdgroup_load(mK1,  sTmp + kk * 36 + (sg_c + 8), 36);
                simdgroup_multiply_accumulate(acc[0][0], mDt0, mK0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], mDt0, mK1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], mDt1, mK0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], mDt1, mK1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Store update into sTmp, then update sM = decay_end * sM + sTmp
            simdgroup_store(acc[0][0], sTmp + (sg_r + 0) * 36 + (sg_c + 0), 36);
            simdgroup_store(acc[0][1], sTmp + (sg_r + 0) * 36 + (sg_c + 8), 36);
            simdgroup_store(acc[1][0], sTmp + (sg_r + 8) * 36 + (sg_c + 0), 36);
            simdgroup_store(acc[1][1], sTmp + (sg_r + 8) * 36 + (sg_c + 8), 36);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float4* mp = reinterpret_cast<threadgroup float4*>(sM + l_row * 132 + k0 + l_col);
            threadgroup const float4* up = reinterpret_cast<threadgroup const float4*>(sTmp + l_row * 36 + l_col);
            mp[0] = fma(mp[0], decay_end, up[0]);
            mp[1] = fma(mp[1], decay_end, up[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 3. Write final M_sub [32 rows, 128 cols] back to state_all[out_slots[0]] ONCE!
    device float* dst_base = state_all + ulong(p.out_slots[0]) * p.slot_state_stride_floats + m_global_off;
    for (uint r = sgid; r < 32; r += 4) {
        device float4* dst = reinterpret_cast<device float4*>(dst_base + ulong(r) * p.head_dim);
        dst[lane] = reinterpret_cast<threadgroup const float4*>(sM + r * 132)[lane];
    }
}

// ============================================================================
// 5. Fused per-head RMSNorm (ssm_norm[128]) * sigmoid(z) (Qwen4 uses sigmoid!)
// ============================================================================
kernel void deltanet_norm_sigmoid_gate(
    device const float*     attn_out  [[buffer(0)]],
    device const float*     qkvz      [[buffer(1)]],
    device const float*     ssm_norm  [[buffer(2)]],
    device float*           out       [[buffer(3)]],
    constant DeltaNetParams& p        [[buffer(4)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]]) {
    const uint h = tgid.x;
    const uint tok = tgid.y;
    if (h >= p.num_v_heads || tok >= p.n_tok) return;

    const ulong o_off = (ulong(tok) * p.num_v_heads + h) * p.head_dim;
    const ulong z_off = ulong(tok) * p.qkvz_stride + p.conv_channels + ulong(h) * p.head_dim;

    float4 x = reinterpret_cast<device const float4*>(attn_out + o_off)[lane];
    float4 z = reinterpret_cast<device const float4*>(qkvz + z_off)[lane];
    float4 w = reinterpret_cast<device const float4*>(ssm_norm)[lane];

    float sum_sq = simd_sum(dot(x, x));
    float inv_rms = rsqrt(sum_sq / float(p.head_dim) + p.eps);

    float4 gz = float4(sigmoid_f32(z.x), sigmoid_f32(z.y), sigmoid_f32(z.z), sigmoid_f32(z.w));
    reinterpret_cast<device float4*>(out + o_off)[lane] = x * inv_rms * w * gz;
}
