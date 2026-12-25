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
// 4a-fused. DECODE / MTP Register-Resident DeltaNet Recurrence WITH fused
//           per-head Q/K L2-norm and beta/decay computation (2 rows/SG).
//           Eliminates 60 kernel launches + 60 qkv_conv/beta/gate roundtrips/token!
// Grid: (head_dim / 8 = 16, num_v_heads = 32, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void deltanet_recurrence_decode_fused(
    device const float*     qkv_conv    [[buffer(0)]],
    device const float*     ba_in       [[buffer(1)]],
    device const float*     ssm_a       [[buffer(2)]],
    device const float*     dt_bias     [[buffer(3)]],
    device const float*     state_in    [[buffer(4)]],
    device float*           state_all   [[buffer(5)]],
    device float*           attn_out    [[buffer(6)]],
    constant DeltaNetParams& p          [[buffer(7)]],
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
    const float eps_sq = p.eps * p.eps;
    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];

    float4 m0 = reinterpret_cast<device const float4*>(state_in + row0_off)[lane];
    float4 m1 = reinterpret_cast<device const float4*>(state_in + row1_off)[lane];

    const uint q_base_off = hk * p.head_dim;
    const uint k_base_off = p.num_k_heads * p.head_dim + hk * p.head_dim;
    const uint v_base_off = 2 * p.num_k_heads * p.head_dim + h * p.head_dim;

    for (uint t = 0; t < p.n_tok; ++t) {
        const ulong t_off = ulong(t) * p.conv_channels;
        float4 q_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + q_base_off)[lane];
        float4 k_vec = reinterpret_cast<device const float4*>(qkv_conv + t_off + k_base_off)[lane];
        // Fused per-head L2 norm on Q and K (exact match to deltanet_qk_l2norm!)
        float q_inv = rsqrt(max(simd_sum(dot(q_vec, q_vec)), eps_sq));
        float k_inv = rsqrt(max(simd_sum(dot(k_vec, k_vec)), eps_sq));
        q_vec *= q_inv;
        k_vec *= k_inv;

        const float v0 = qkv_conv[t_off + v_base_off + j0];
        const float v1 = qkv_conv[t_off + v_base_off + j0 + 1];

        // Fused beta & log-decay gate (exact match to deltanet_beta_gate!)
        const ulong ba_off = ulong(t) * (2 * p.num_v_heads);
        const float beta  = sigmoid_f32(ba_in[ba_off + h]);
        const float decay = exp(a_h * softplus_f32(ba_in[ba_off + p.num_v_heads + h] + dt_h));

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
