#include "common.metal"

struct PleParams {
    uint n_tok;
    uint hidden;       // 2048
    uint hc;           // 4
    uint ple_dim;      // 128 (per head)
    uint n_heads;      // 16 (total emb = 2048)
    uint conv_kernel;  // 4
    uint conv_dil;     // 3 (ple_ngram_size)
    uint hist_frames;  // 9 = (4 - 1) * 3
    uint save_all_slots;
    uint out_slots[4];
    uint slot_conv_stride_floats;  // 9 * 8192
    float eps;         // 1e-6f
};

// ============================================================================
// 1. Dequantize staged Q4_0 PLE rows (16 rows x 128 elems = 2048 floats/tok)
// Grid: (n_heads * (ple_dim / 32) = 64, n_tok, 1), Threadgroup: (32, 1, 1).
// ============================================================================
kernel void ple_dequant_q4_0(
    device const block_q4_0* staged_q4 [[buffer(0)]],  // [n_tok, 64 blocks]
    device float*            ple_emb   [[buffer(1)]],  // [n_tok, 2048]
    constant PleParams&      p         [[buffer(2)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]]) {
    const uint blk_idx = tgid.x;  // 0..63
    const uint tok = tgid.y;
    const uint blocks_per_tok = (p.n_heads * p.ple_dim) / QK4_0;
    if (blk_idx >= blocks_per_tok || tok >= p.n_tok) return;

    device const block_q4_0* b = staged_q4 + ulong(tok) * blocks_per_tok + blk_idx;
    const float d = float(b->d);
    const uint j = lane & 15;
    const int q = (lane < 16) ? (int(b->qs[j] & 0x0F) - 8) : (int(b->qs[j] >> 4) - 8);
    ple_emb[ulong(tok) * (p.n_heads * p.ple_dim) + blk_idx * QK4_0 + lane] = float(q) * d;
}

kernel void ple_dequant_iq4_nl(
    device const block_iq4_nl* staged_iq4 [[buffer(0)]],  // [n_tok, 64 blocks]
    device float*              ple_emb    [[buffer(1)]],  // [n_tok, 2048]
    constant PleParams&        p          [[buffer(2)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]]) {
    const uint blk_idx = tgid.x;  // 0..63
    const uint tok = tgid.y;
    const uint blocks_per_tok = (p.n_heads * p.ple_dim) / QK4_0;
    if (blk_idx >= blocks_per_tok || tok >= p.n_tok) return;

    device const block_iq4_nl* b = staged_iq4 + ulong(tok) * blocks_per_tok + blk_idx;
    const float d = float(b->d);
    const uint j = lane & 15;
    const uint idx = (lane < 16) ? uint(b->qs[j] & 0x0F) : uint(b->qs[j] >> 4);
    ple_emb[ulong(tok) * (p.n_heads * p.ple_dim) + blk_idx * QK4_0 + lane] = float(kValuesIQ4NL[idx]) * d;
}

// ============================================================================
// 2. Fused PLE grouped RMSNorm (key & query) + signed-sqrt stream gate +
//    gated value broadcast + grouped RMSNorm (ple_norm_conv) for dilated conv1d!
// Grid: (hc = 4, n_tok, 1), Threadgroup: (256, 1, 1) -> 8 SIMDgroups.
// ============================================================================
kernel void ple_gate_value_norm(
    device const float* key       [[buffer(0)]],  // [n_tok, 4, 2048]
    device const float* value     [[buffer(1)]],  // [n_tok, 2048]
    device const float* hidden    [[buffer(2)]],  // [n_tok, 4, 2048]
    device const float* w_nkey    [[buffer(3)]],  // [4, 2048]
    device const float* w_nquery  [[buffer(4)]],  // [4, 2048]
    device const float* w_nconv   [[buffer(5)]],  // [4, 2048]
    device float*       gated_out [[buffer(6)]],  // [n_tok, 4, 2048]
    device float*       norm_out  [[buffer(7)]],  // [n_tok, 4, 2048] (input to dilated conv1d)
    constant PleParams& p         [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint tok = tgid.y;
    if (s >= p.hc || tok >= p.n_tok) return;

    const ulong st_off = (ulong(tok) * p.hc + s) * p.hidden;
    const ulong w_off  = ulong(s) * p.hidden;
    const uint n4 = p.hidden / 4;

    device const float4* kv = reinterpret_cast<device const float4*>(key + st_off);
    device const float4* hv = reinterpret_cast<device const float4*>(hidden + st_off);
    device const float4* vv = reinterpret_cast<device const float4*>(value + ulong(tok) * p.hidden);
    device const float4* wk = reinterpret_cast<device const float4*>(w_nkey + w_off);
    device const float4* wq = reinterpret_cast<device const float4*>(w_nquery + w_off);
    device const float4* wc = reinterpret_cast<device const float4*>(w_nconv + w_off);

    threadgroup float sg_buf0[8];
    threadgroup float sg_buf1[8];

    // Pass 1: RMS of key and hidden (query) for stream s
    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint i = tid; i < n4; i += 256) {
        float4 k4 = kv[i];
        float4 h4 = hv[i];
        sq_k += dot(k4, k4);
        sq_q += dot(h4, h4);
    }
    float sk = simd_sum(sq_k);
    float sq = simd_sum(sq_q);
    if (lane == 0) { sg_buf0[sgid] = sk; sg_buf1[sgid] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_k = sg_buf0[0]+sg_buf0[1]+sg_buf0[2]+sg_buf0[3]+sg_buf0[4]+sg_buf0[5]+sg_buf0[6]+sg_buf0[7];
    float tot_q = sg_buf1[0]+sg_buf1[1]+sg_buf1[2]+sg_buf1[3]+sg_buf1[4]+sg_buf1[5]+sg_buf1[6]+sg_buf1[7];
    float inv_rms_k = rsqrt(tot_k / float(p.hidden) + p.eps);
    float inv_rms_q = rsqrt(tot_q / float(p.hidden) + p.eps);

    // Pass 2: Stream dot product s = dot(norm(key), norm(query)) / sqrt(hidden)
    // Also compute RMS of value (since gated = value * scalar_gate -> RMS(gated) = |gate| * RMS(value)!)
    float dot_kq = 0.0f;
    float sq_v = 0.0f;
    for (uint i = tid; i < n4; i += 256) {
        float4 kn = kv[i] * inv_rms_k * wk[i];
        float4 qn = hv[i] * inv_rms_q * wq[i];
        dot_kq += dot(kn, qn);
        float4 v4 = vv[i];
        sq_v += dot(v4, v4);
    }
    float sdk = simd_sum(dot_kq);
    float sv  = simd_sum(sq_v);
    if (lane == 0) { sg_buf0[sgid] = sdk; sg_buf1[sgid] = sv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_val = (sg_buf0[0]+sg_buf0[1]+sg_buf0[2]+sg_buf0[3]+sg_buf0[4]+sg_buf0[5]+sg_buf0[6]+sg_buf0[7])
                  * rsqrt(float(p.hidden));
    float tot_v = sg_buf1[0]+sg_buf1[1]+sg_buf1[2]+sg_buf1[3]+sg_buf1[4]+sg_buf1[5]+sg_buf1[6]+sg_buf1[7];

    // Exact Qwen4 signed-sqrt sigmoid gate
    float mag = sqrt(max(fabs(s_val), 1e-6f));
    float sgn = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
    float gate = sigmoid_f32(sgn * mag);

    float inv_rms_gated = rsqrt((tot_v * gate * gate) / float(p.hidden) + p.eps);

    device float4* go = reinterpret_cast<device float4*>(gated_out + st_off);
    device float4* no = reinterpret_cast<device float4*>(norm_out + st_off);
    for (uint i = tid; i < n4; i += 256) {
        float4 g4 = vv[i] * gate;
        go[i] = g4;
        no[i] = g4 * inv_rms_gated * wc[i];
    }
}

// ============================================================================
// 3. Dilated Causal Depthwise Conv1D (kern=4, dil=3 -> taps at t-9, t-6, t-3, t)
//    + SiLU + residual update: hidden += gated + silu(conv_out)
// Grid: (ceil(8192 / 256) = 32, 1, 1), Threadgroup: (256, 1, 1).
// ============================================================================
kernel void ple_dilated_conv1d_silu_add(
    device const float*    norm_in       [[buffer(0)]],  // [n_tok, 8192]
    device const float*    gated_in      [[buffer(1)]],  // [n_tok, 8192]
    device const uint16_t* conv_w_bf16   [[buffer(2)]],  // [8192, 4] BF16 (GGUF dims: (4, 8192))
    device const float*    conv_state_in [[buffer(3)]],  // [9, 8192] (at active slot)
    device float*          conv_state_all[[buffer(4)]],  // base of conv slots
    device float*          hidden        [[buffer(5)]],  // [n_tok, 8192] (in-place)
    constant PleParams&    p             [[buffer(6)]],
    uint c                               [[thread_position_in_grid]]) {
    const uint hc_dim = p.hc * p.hidden;
    if (c >= hc_dim) return;

    const float w0 = bf16_to_f32(conv_w_bf16[ulong(c) * 4 + 0]);
    const float w1 = bf16_to_f32(conv_w_bf16[ulong(c) * 4 + 1]);
    const float w2 = bf16_to_f32(conv_w_bf16[ulong(c) * 4 + 2]);
    const float w3 = bf16_to_f32(conv_w_bf16[ulong(c) * 4 + 3]);

    // 9-frame rolling shift register: h[0] = t-9, ..., h[8] = t-1
    float h[9];
    #pragma unroll
    for (uint k = 0; k < 9; ++k) {
        h[k] = conv_state_in[k * hc_dim + c];
    }

    for (uint t = 0; t < p.n_tok; ++t) {
        const ulong idx = ulong(t) * hc_dim + c;
        const float x = norm_in[idx];
        // Dilated taps: t-9 (h[0]), t-6 (h[3]), t-3 (h[6]), t (x)
        const float conv_val = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
        const float add_val = gated_in[idx] + silu_f32(conv_val);
        hidden[idx] += add_val;

        // Shift rolling history by 1
        #pragma unroll
        for (uint k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = x;

        if (p.save_all_slots && t < 4) {
            device float* dst = conv_state_all + ulong(p.out_slots[t]) * p.slot_conv_stride_floats;
            #pragma unroll
            for (uint k = 0; k < 9; ++k) dst[k * hc_dim + c] = h[k];
        }
    }

    if (!p.save_all_slots) {
        device float* dst = conv_state_all + ulong(p.out_slots[0]) * p.slot_conv_stride_floats;
        #pragma unroll
        for (uint k = 0; k < 9; ++k) dst[k * hc_dim + c] = h[k];
    }
}

kernel void ple_dilated_conv1d_silu_add_f16(
    device const float* norm_in        [[buffer(0)]],  // [n_tok, 8192]
    device const float* gated_in       [[buffer(1)]],  // [n_tok, 8192]
    device const half*  conv_w_f16     [[buffer(2)]],  // [8192, 4] F16 (GGUF dims: (4, 8192))
    device const float* conv_state_in  [[buffer(3)]],  // [9, 8192] (at active slot)
    device float*       conv_state_all [[buffer(4)]],  // base of conv slots
    device float*       hidden         [[buffer(5)]],  // [n_tok, 8192] (in-place)
    constant PleParams& p              [[buffer(6)]],
    uint c                             [[thread_position_in_grid]]) {
    const uint hc_dim = p.hc * p.hidden;
    if (c >= hc_dim) return;

    const float w0 = float(conv_w_f16[ulong(c) * 4 + 0]);
    const float w1 = float(conv_w_f16[ulong(c) * 4 + 1]);
    const float w2 = float(conv_w_f16[ulong(c) * 4 + 2]);
    const float w3 = float(conv_w_f16[ulong(c) * 4 + 3]);

    float h[9];
    #pragma unroll
    for (uint k = 0; k < 9; ++k) {
        h[k] = conv_state_in[k * hc_dim + c];
    }

    for (uint t = 0; t < p.n_tok; ++t) {
        const ulong idx = ulong(t) * hc_dim + c;
        const float x = norm_in[idx];
        const float conv_val = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
        const float add_val = gated_in[idx] + silu_f32(conv_val);
        hidden[idx] += add_val;

        #pragma unroll
        for (uint k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = x;

        if (p.save_all_slots && t < 4) {
            device float* dst = conv_state_all + ulong(p.out_slots[t]) * p.slot_conv_stride_floats;
            #pragma unroll
            for (uint k = 0; k < 9; ++k) dst[k * hc_dim + c] = h[k];
        }
    }

    if (!p.save_all_slots) {
        device float* dst = conv_state_all + ulong(p.out_slots[0]) * p.slot_conv_stride_floats;
        #pragma unroll
        for (uint k = 0; k < 9; ++k) dst[k * hc_dim + c] = h[k];
    }
}
