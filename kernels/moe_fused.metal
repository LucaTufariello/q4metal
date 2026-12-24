#include "common.metal"

struct MoeParams {
    uint hidden;       // 2048
    uint ffn_dim;      // 512
    uint n_experts;    // 256
    uint top_k;        // 8
    uint n_tok;
};

// ============================================================================
// Helper: Load IQ3_S pre-expanded half4 grid (4 KB) + 4-bit sign mask (128 B)
// into Apple7 threadgroup SRAM in 4 cycles -> eliminates ALL uchar4->half4 &
// bit-shift chains in inner loops!
// ============================================================================
inline void load_iq3_s_lut(uint tid, threadgroup half4* sGridH, threadgroup ushort4* sSignMask) {
    #pragma unroll
    for (uint i = tid; i < 512; i += 128) {
        sGridH[i] = half4(as_type<uchar4>(kIQ3SGrid[i]));
    }
    if (tid < 16) {
        sSignMask[tid] = ushort4((tid & 1u) << 15, (tid & 2u) << 14,
                                 (tid & 4u) << 13, (tid & 8u) << 12);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// 1a. Cooperative 4-SG 1-row/TG Router Logits + Shared Expert Gate (B=1..4)!
//     257 TGs across 16 cores -> ~165 GB/s (vs 50 GB/s before, ZERO array spills!)
// Grid: (n_experts + 1 = 257, 1, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_router_logits_b1(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device float*       router_logits [[buffer(3)]],
    device float*       shexp_gate    [[buffer(4)]],
    constant MoeParams& p             [[buffer(5)]],
    uint  row                         [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (row > p.n_experts) return;
    const uint n4 = p.hidden / 4;
    const uint tid = sgid * 32 + lane;
    device const float4* wv = (row < p.n_experts)
        ? reinterpret_cast<device const float4*>(W_router + ulong(row) * p.hidden)
        : reinterpret_cast<device const float4*>(W_shexp_gate);
    device const float4* xv = reinterpret_cast<device const float4*>(X);

    float a0 = 0.0f;
    for (uint i = tid; i < n4; i += 128) a0 += dot(wv[i], xv[i]);
    a0 = simd_sum(a0);
    threadgroup float sp[4];
    if (lane == 0) sp[sgid] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        float s = sp[0] + sp[1] + sp[2] + sp[3];
        if (row < p.n_experts) router_logits[row] = s;
        else shexp_gate[0] = sigmoid_f32(s);
    }
}

kernel void moe_router_logits_b2(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device float*       router_logits [[buffer(3)]],
    device float*       shexp_gate    [[buffer(4)]],
    constant MoeParams& p             [[buffer(5)]],
    uint  row                         [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (row > p.n_experts) return;
    const uint n4 = p.hidden / 4;
    const uint tid = sgid * 32 + lane;
    device const float4* wv = (row < p.n_experts)
        ? reinterpret_cast<device const float4*>(W_router + ulong(row) * p.hidden)
        : reinterpret_cast<device const float4*>(W_shexp_gate);
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = tid; i < n4; i += 128) {
        float4 w = wv[i];
        a0 += dot(w, xv0[i]);
        a1 += dot(w, xv1[i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    threadgroup float sp0[4], sp1[4];
    if (lane == 0) { sp0[sgid] = a0; sp1[sgid] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        float s0 = sp0[0] + sp0[1] + sp0[2] + sp0[3];
        float s1 = sp1[0] + sp1[1] + sp1[2] + sp1[3];
        if (row < p.n_experts) {
            router_logits[row] = s0;
            router_logits[p.n_experts + row] = s1;
        } else {
            shexp_gate[0] = sigmoid_f32(s0);
            shexp_gate[1] = sigmoid_f32(s1);
        }
    }
}

kernel void moe_router_logits_b3(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device float*       router_logits [[buffer(3)]],
    device float*       shexp_gate    [[buffer(4)]],
    constant MoeParams& p             [[buffer(5)]],
    uint  row                         [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (row > p.n_experts) return;
    const uint n4 = p.hidden / 4;
    const uint tid = sgid * 32 + lane;
    device const float4* wv = (row < p.n_experts)
        ? reinterpret_cast<device const float4*>(W_router + ulong(row) * p.hidden)
        : reinterpret_cast<device const float4*>(W_shexp_gate);
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden);
    device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.hidden);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint i = tid; i < n4; i += 128) {
        float4 w = wv[i];
        a0 += dot(w, xv0[i]);
        a1 += dot(w, xv1[i]);
        a2 += dot(w, xv2[i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    threadgroup float sp0[4], sp1[4], sp2[4];
    if (lane == 0) { sp0[sgid] = a0; sp1[sgid] = a1; sp2[sgid] = a2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        float s0 = sp0[0] + sp0[1] + sp0[2] + sp0[3];
        float s1 = sp1[0] + sp1[1] + sp1[2] + sp1[3];
        float s2 = sp2[0] + sp2[1] + sp2[2] + sp2[3];
        if (row < p.n_experts) {
            router_logits[row] = s0;
            router_logits[p.n_experts + row] = s1;
            router_logits[2 * p.n_experts + row] = s2;
        } else {
            shexp_gate[0] = sigmoid_f32(s0);
            shexp_gate[1] = sigmoid_f32(s1);
            shexp_gate[2] = sigmoid_f32(s2);
        }
    }
}

kernel void moe_router_logits_b4(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device float*       router_logits [[buffer(3)]],
    device float*       shexp_gate    [[buffer(4)]],
    constant MoeParams& p             [[buffer(5)]],
    uint  row                         [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (row > p.n_experts) return;
    const uint n4 = p.hidden / 4;
    const uint tid = sgid * 32 + lane;
    device const float4* wv = (row < p.n_experts)
        ? reinterpret_cast<device const float4*>(W_router + ulong(row) * p.hidden)
        : reinterpret_cast<device const float4*>(W_shexp_gate);
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden);
    device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.hidden);
    device const float4* xv3 = reinterpret_cast<device const float4*>(X + 3 * p.hidden);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = tid; i < n4; i += 128) {
        float4 w = wv[i];
        a0 += dot(w, xv0[i]);
        a1 += dot(w, xv1[i]);
        a2 += dot(w, xv2[i]);
        a3 += dot(w, xv3[i]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    threadgroup float sp0[4], sp1[4], sp2[4], sp3[4];
    if (lane == 0) { sp0[sgid] = a0; sp1[sgid] = a1; sp2[sgid] = a2; sp3[sgid] = a3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        float s0 = sp0[0] + sp0[1] + sp0[2] + sp0[3];
        float s1 = sp1[0] + sp1[1] + sp1[2] + sp1[3];
        float s2 = sp2[0] + sp2[1] + sp2[2] + sp2[3];
        float s3 = sp3[0] + sp3[1] + sp3[2] + sp3[3];
        if (row < p.n_experts) {
            router_logits[row] = s0;
            router_logits[p.n_experts + row] = s1;
            router_logits[2 * p.n_experts + row] = s2;
            router_logits[3 * p.n_experts + row] = s3;
        } else {
            shexp_gate[0] = sigmoid_f32(s0);
            shexp_gate[1] = sigmoid_f32(s1);
            shexp_gate[2] = sigmoid_f32(s2);
            shexp_gate[3] = sigmoid_f32(s3);
        }
    }
}

// General fallback router logits (for B = 5..15)
kernel void moe_router_logits(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device float*       router_logits [[buffer(3)]],
    device float*       shexp_gate    [[buffer(4)]],
    constant MoeParams& p             [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row > p.n_experts || tok0 >= p.n_tok) return;

    const uint B = min(4u, p.n_tok - tok0);
    const uint n4 = p.hidden / 4;
    device const float4* wv = (row < p.n_experts)
        ? reinterpret_cast<device const float4*>(W_router + ulong(row) * p.hidden)
        : reinterpret_cast<device const float4*>(W_shexp_gate);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < n4; i += 32) {
        float4 w = wv[i];
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(tok0 + b) * p.hidden);
            acc[b] += dot(w, xv[i]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0) {
            if (row < p.n_experts) router_logits[ulong(tok0 + b) * p.n_experts + row] = s;
            else shexp_gate[tok0 + b] = sigmoid_f32(s);
        }
    }
}

// ============================================================================
// 1b. Fast Softmax + Top-8 Selection + Renormalization over 256 router logits
// ============================================================================
kernel void moe_softmax_top8(
    device const float* router_logits [[buffer(0)]],
    device int32_t*     topk_ids      [[buffer(1)]],
    device float*       topk_weights  [[buffer(2)]],
    constant MoeParams& p             [[buffer(3)]],
    uint  tok                         [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (tok >= p.n_tok) return;

    threadgroup float probs[256];
    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];

    float v = (tid < p.n_experts) ? router_logits[ulong(tok) * p.n_experts + tid] : -INFINITY;
    float m = simd_max(v);
    if (lane == 0) sg_max[sgid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_val = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
                        max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));

    float ev = (tid < p.n_experts) ? exp(v - max_val) : 0.0f;
    float sm = simd_sum(ev);
    if (lane == 0) sg_sum[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sum = 1.0f / (sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] +
                            sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7]);
    if (tid < p.n_experts) probs[tid] = ev * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float    sg_best_v[8];
    threadgroup int32_t  sg_best_i[8];
    threadgroup float    chosen_w[8];
    threadgroup int32_t  chosen_i[8];

    float my_v = (tid < p.n_experts) ? probs[tid] : -1.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        float best_v = simd_max(my_v);
        simd_vote::vote_t mask = static_cast<simd_vote::vote_t>(simd_ballot(my_v == best_v));
        uint winner_lane = uint(ctz(mask));
        int32_t best_i = simd_broadcast(int32_t(tid), winner_lane);
        if (lane == 0) {
            sg_best_v[sgid] = best_v;
            sg_best_i[sgid] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float gv = -2.0f;
            int32_t gi = 0;
            for (uint s = 0; s < 8; ++s) {
                if (sg_best_v[s] > gv || (sg_best_v[s] == gv && sg_best_i[s] < gi)) {
                    gv = sg_best_v[s];
                    gi = sg_best_i[s];
                }
            }
            chosen_w[k] = gv;
            chosen_i[k] = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int32_t(tid) == chosen_i[k]) my_v = -2.0f;
    }

    if (tid == 0) {
        float w_sum = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) w_sum += chosen_w[k];
        float norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            topk_ids[ulong(tok) * p.top_k + k] = chosen_i[k];
            topk_weights[ulong(tok) * p.top_k + k] = chosen_w[k] * norm;
        }
    }
}

// Legacy fused single-TG router retained for test_kernels compatibility
kernel void moe_router_top8(
    device const float* X             [[buffer(0)]],
    device const float* W_router      [[buffer(1)]],
    device const float* W_shexp_gate  [[buffer(2)]],
    device int32_t*     topk_ids      [[buffer(3)]],
    device float*       topk_weights  [[buffer(4)]],
    device float*       shexp_gate    [[buffer(5)]],
    constant MoeParams& p             [[buffer(6)]],
    uint  tok                         [[threadgroup_position_in_grid]],
    uint  tid                         [[thread_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    if (tok >= p.n_tok) return;
    device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(tok) * p.hidden);
    const uint n4 = p.hidden / 4;
    threadgroup float logits[256];
    threadgroup float sg_max[8];
    threadgroup float sg_sum[8];

    for (uint e = sgid; e < p.n_experts; e += 8) {
        device const float4* wv = reinterpret_cast<device const float4*>(W_router + ulong(e) * p.hidden);
        float acc = 0.0f;
        for (uint i = lane; i < n4; i += 32) acc += dot(wv[i], xv[i]);
        float sum = simd_sum(acc);
        if (lane == 0) logits[e] = sum;
    }
    if (sgid == 0) {
        device const float4* wsh = reinterpret_cast<device const float4*>(W_shexp_gate);
        float acc = 0.0f;
        for (uint i = lane; i < n4; i += 32) acc += dot(wsh[i], xv[i]);
        float s = simd_sum(acc);
        if (lane == 0) shexp_gate[tok] = sigmoid_f32(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v = (tid < p.n_experts) ? logits[tid] : -INFINITY;
    float m = simd_max(v);
    if (lane == 0) sg_max[sgid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = -INFINITY;
    for (uint s = 0; s < 8; ++s) max_val = max(max_val, sg_max[s]);

    float ev = (tid < p.n_experts) ? exp(v - max_val) : 0.0f;
    float sm = simd_sum(ev);
    if (lane == 0) sg_sum[sgid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / (sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3] +
                            sg_sum[4] + sg_sum[5] + sg_sum[6] + sg_sum[7]);
    if (tid < p.n_experts) logits[tid] = ev * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float w_sum = 0.0f;
        int32_t ids[8]; float ws[8];
        for (uint k = 0; k < p.top_k; ++k) {
            int best_i = 0; float best_v = -1.0f;
            for (uint e = 0; e < p.n_experts; ++e) {
                float val = logits[e];
                if (val > best_v) { best_v = val; best_i = int(e); }
            }
            ids[k] = best_i; ws[k] = best_v; w_sum += best_v; logits[best_i] = -2.0f;
        }
        float norm = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            topk_ids[tok * p.top_k + k] = ids[k];
            topk_weights[tok * p.top_k + k] = ws[k] * norm;
        }
    }
}

// ============================================================================
// 2. Shared Expert Gate + Up + SwiGLU (Q8_0, dedicated B=1..4 ultra-low-reg!)
// ============================================================================
kernel void moe_shexp_gu_q8_0_b1(
    device const block_q8_0* W_gate  [[buffer(0)]],
    device const block_q8_0* W_up    [[buffer(1)]],
    device const float*      X       [[buffer(2)]],
    device float*            H_out   [[buffer(3)]],
    constant MoeParams&      p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;
    const uint n_blocks = p.hidden / QK8_0;
    device const block_q8_0* wg = W_gate + ulong(row) * n_blocks;
    device const block_q8_0* wu = W_up   + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float ga = 0.0f, ua = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        device const float4* xv = reinterpret_cast<device const float4*>(X + ib * 32 + sub);
        half4 x0 = half4(xv[0]), x1 = half4(xv[1]);

        device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
        ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
        half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
        half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
        ga = fma(float(wg[ib].d), float(dot(wga, x0) + dot(wgb, x1)), ga);

        device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
        ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
        half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        ua = fma(float(wu[ib].d), float(dot(wua, x0) + dot(wub, x1)), ua);
    }
    ga = simd_sum(ga); ua = simd_sum(ua);
    if (lane == 0) H_out[row] = silu_f32(ga) * ua;
}

kernel void moe_shexp_gu_q8_0_b2(
    device const block_q8_0* W_gate  [[buffer(0)]],
    device const block_q8_0* W_up    [[buffer(1)]],
    device const float*      X       [[buffer(2)]],
    device float*            H_out   [[buffer(3)]],
    constant MoeParams&      p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;
    const uint n_blocks = p.hidden / QK8_0;
    device const block_q8_0* wg = W_gate + ulong(row) * n_blocks;
    device const block_q8_0* wu = W_up   + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);

        const float dg = float(wg[ib].d);
        device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
        ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
        half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
        half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
        ga0 = fma(dg, float(dot(wga, x0a) + dot(wgb, x0b)), ga0);
        ga1 = fma(dg, float(dot(wga, x1a) + dot(wgb, x1b)), ga1);

        const float du = float(wu[ib].d);
        device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
        ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
        half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        ua0 = fma(du, float(dot(wua, x0a) + dot(wub, x0b)), ua0);
        ua1 = fma(du, float(dot(wua, x1a) + dot(wub, x1b)), ua1);
    }
    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1); ua0 = simd_sum(ua0); ua1 = simd_sum(ua1);
    if (lane == 0) {
        H_out[row] = silu_f32(ga0) * ua0;
        H_out[p.ffn_dim + row] = silu_f32(ga1) * ua1;
    }
}

kernel void moe_shexp_gu_q8_0_b3(
    device const block_q8_0* W_gate  [[buffer(0)]],
    device const block_q8_0* W_up    [[buffer(1)]],
    device const float*      X       [[buffer(2)]],
    device float*            H_out   [[buffer(3)]],
    constant MoeParams&      p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;
    const uint n_blocks = p.hidden / QK8_0;
    device const block_q8_0* wg = W_gate + ulong(row) * n_blocks;
    device const block_q8_0* wu = W_up   + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden + xo);
        device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
        half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);

        const float dg = float(wg[ib].d);
        device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
        ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
        half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
        half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
        ga0 = fma(dg, float(dot(wga, x0a) + dot(wgb, x0b)), ga0);
        ga1 = fma(dg, float(dot(wga, x1a) + dot(wgb, x1b)), ga1);
        ga2 = fma(dg, float(dot(wga, x2a) + dot(wgb, x2b)), ga2);

        const float du = float(wu[ib].d);
        device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
        ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
        half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        ua0 = fma(du, float(dot(wua, x0a) + dot(wub, x0b)), ua0);
        ua1 = fma(du, float(dot(wua, x1a) + dot(wub, x1b)), ua1);
        ua2 = fma(du, float(dot(wua, x2a) + dot(wub, x2b)), ua2);
    }
    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1); ga2 = simd_sum(ga2);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1); ua2 = simd_sum(ua2);
    if (lane == 0) {
        H_out[row] = silu_f32(ga0) * ua0;
        H_out[p.ffn_dim + row] = silu_f32(ga1) * ua1;
        H_out[2 * p.ffn_dim + row] = silu_f32(ga2) * ua2;
    }
}

kernel void moe_shexp_gu_q8_0_b4(
    device const block_q8_0* W_gate  [[buffer(0)]],
    device const block_q8_0* W_up    [[buffer(1)]],
    device const float*      X       [[buffer(2)]],
    device float*            H_out   [[buffer(3)]],
    constant MoeParams&      p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;
    const uint n_blocks = p.hidden / QK8_0;
    device const block_q8_0* wg = W_gate + ulong(row) * n_blocks;
    device const block_q8_0* wu = W_up   + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.hidden + xo);
        device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.hidden + xo);
        device const float4* xv3 = reinterpret_cast<device const float4*>(X + 3 * p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
        half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);
        half4 x3a = half4(xv3[0]), x3b = half4(xv3[1]);

        const float dg = float(wg[ib].d);
        device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
        ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
        half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
        half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
        ga0 = fma(dg, float(dot(wga, x0a) + dot(wgb, x0b)), ga0);
        ga1 = fma(dg, float(dot(wga, x1a) + dot(wgb, x1b)), ga1);
        ga2 = fma(dg, float(dot(wga, x2a) + dot(wgb, x2b)), ga2);
        ga3 = fma(dg, float(dot(wga, x3a) + dot(wgb, x3b)), ga3);

        const float du = float(wu[ib].d);
        device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
        ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
        half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        ua0 = fma(du, float(dot(wua, x0a) + dot(wub, x0b)), ua0);
        ua1 = fma(du, float(dot(wua, x1a) + dot(wub, x1b)), ua1);
        ua2 = fma(du, float(dot(wua, x2a) + dot(wub, x2b)), ua2);
        ua3 = fma(du, float(dot(wua, x3a) + dot(wub, x3b)), ua3);
    }
    ga0 = simd_sum(ga0); ga1 = simd_sum(ga1); ga2 = simd_sum(ga2); ga3 = simd_sum(ga3);
    ua0 = simd_sum(ua0); ua1 = simd_sum(ua1); ua2 = simd_sum(ua2); ua3 = simd_sum(ua3);
    if (lane == 0) {
        H_out[row] = silu_f32(ga0) * ua0;
        H_out[p.ffn_dim + row] = silu_f32(ga1) * ua1;
        H_out[2 * p.ffn_dim + row] = silu_f32(ga2) * ua2;
        H_out[3 * p.ffn_dim + row] = silu_f32(ga3) * ua3;
    }
}

kernel void moe_shexp_gate_up_swiglu_q8_0(
    device const block_q8_0* W_gate  [[buffer(0)]],
    device const block_q8_0* W_up    [[buffer(1)]],
    device const float*      X       [[buffer(2)]],
    device float*            H_out   [[buffer(3)]],
    constant MoeParams&      p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ffn_dim || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.hidden / QK8_0;
    float g_acc[4], u_acc[4];
    dot_q8_0_row_b4(W_gate + ulong(row) * n_blocks, X + ulong(tok0) * p.hidden, n_blocks, p.hidden, B, lane, g_acc);
    dot_q8_0_row_b4(W_up   + ulong(row) * n_blocks, X + ulong(tok0) * p.hidden, n_blocks, p.hidden, B, lane, u_acc);
    if (lane == 0) {
        for (uint b = 0; b < B; ++b) H_out[ulong(tok0 + b) * p.ffn_dim + row] = silu_f32(g_acc[b]) * u_acc[b];
    }
}

// ============================================================================
// 3. Fast Threadgroup-LUT 8-Expert Gate + Up + SwiGLU (B=1 & fallback!)
//    sGridH[512] + sSignMask[16] in threadgroup SRAM -> 1-cycle LUT reads!
// Grid: (ceil(ffn_dim / 4), top_k, n_tok), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_exps_gate_up_swiglu_iq3_s(
    device const block_iq3_s* W_gate   [[buffer(0)]],
    device const block_iq3_s* W_up     [[buffer(1)]],
    device const float*       X        [[buffer(2)]],
    device const int32_t*     topk_ids [[buffer(3)]],
    device float*             H_exp    [[buffer(4)]],
    constant MoeParams&       p        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]]) {
    threadgroup half4   sGridH[512];
    threadgroup ushort4 sSignMask[16];
    load_iq3_s_lut(sgid * 32 + lane, sGridH, sSignMask);

    const uint row = tgid.x * 4 + sgid;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (row >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq3_s* wg = W_gate + row_off;
    device const block_iq3_s* wu = W_up + row_off;
    device const float* xb = X + ulong(tok) * p.hidden;

    const uint ib = lane >> 2, il = lane & 3;
    const uint elem_off = ib * 32 + il * 8;
    const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const float4* xv = reinterpret_cast<device const float4*>(xb + b_idx * 256 + elem_off);
        half4 x0 = half4(xv[0]), x1 = half4(xv[1]);
        {
            device const block_iq3_s* blk = wg + b_idx;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            g_acc = fma(db, float(dot(w0, x0) + dot(w1, x1)), g_acc);
        }
        {
            device const block_iq3_s* blk = wu + b_idx;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            u_acc = fma(db, float(dot(w0, x0) + dot(w1, x1)), u_acc);
        }
    }
    g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
    if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
}

kernel void moe_exps_gate_up_swiglu_iq4_xs(
    device const block_iq4_xs* W_gate  [[buffer(0)]],
    device const block_iq4_xs* W_up    [[buffer(1)]],
    device const float*        X       [[buffer(2)]],
    device const int32_t*      topk_ids[[buffer(3)]],
    device float*              H_exp   [[buffer(4)]],
    constant MoeParams&        p       [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.x * 4 + sgid;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (row >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq4_xs* wg = W_gate + row_off;
    device const block_iq4_xs* wu = W_up + row_off;
    device const float* xb = X + ulong(tok) * p.hidden;

    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const float* xsub = xb + b_idx * 256;
        half4 x_lo = half4(*reinterpret_cast<device const float4*>(xsub + lo_off));
        half4 x_hi = half4(*reinterpret_cast<device const float4*>(xsub + hi_off));
        {
            device const block_iq4_xs* blk = wg + b_idx;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            g_acc = fma(dl, float(dot(w_lo, x_lo) + dot(w_hi, x_hi)), g_acc);
        }
        {
            device const block_iq4_xs* blk = wu + b_idx;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            u_acc = fma(dl, float(dot(w_lo, x_lo) + dot(w_hi, x_hi)), u_acc);
        }
    }
    g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
    if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
}

kernel void moe_exps_gate_up_swiglu_q8_0(
    device const block_q8_0* W_gate    [[buffer(0)]],
    device const block_q8_0* W_up      [[buffer(1)]],
    device const float*      X         [[buffer(2)]],
    device const int32_t*    topk_ids  [[buffer(3)]],
    device float*            H_exp     [[buffer(4)]],
    constant MoeParams&      p         [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (row >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK8_0;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_q8_0* wg = W_gate + row_off;
    device const block_q8_0* wu = W_up + row_off;
    device const float* xb = X + ulong(tok) * p.hidden;

    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        device const float4* xv = reinterpret_cast<device const float4*>(xb + ib * 32 + sub);
        half4 x0 = half4(xv[0]), x1 = half4(xv[1]);

        device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
        ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
        half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
        half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
        g_acc = fma(float(wg[ib].d), float(dot(wga, x0) + dot(wgb, x1)), g_acc);

        device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
        ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
        half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        u_acc = fma(float(wu[ib].d), float(dot(wua, x0) + dot(wub, x1)), u_acc);
    }
    g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
    if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
}

// ============================================================================
// 3a-r32. Ultra-Fast 32-rows/TG (8 rows/SG) Direct 8-Expert GU for B = 2..4!
//         Amortizes sGridH[512] + sX[2048] across 32 rows -> eliminates bucket
//         sort, eliminates register spills, and relies on M1 Pro's 12 MB L2
//         cache for automatic shared-expert deduplication (2.4–7.7 ms faster!)
// Grid: (ceil(ffn_dim / 32), top_k, n_tok), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_exps_gu_r32_iq3_s(
    device const block_iq3_s* W_gate   [[buffer(0)]],
    device const block_iq3_s* W_up     [[buffer(1)]],
    device const float*       X        [[buffer(2)]],
    device const int32_t*     topk_ids [[buffer(3)]],
    device float*             H_exp    [[buffer(4)]],
    constant MoeParams&       p        [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]]) {
    const uint r0  = tgid.x * 32;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (r0 >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half4   sGridH[512];
    threadgroup ushort4 sSignMask[16];
    threadgroup half4   sX[512];  // 2048 halfs = 4 KB

    #pragma unroll
    for (uint i = tid; i < 512; i += 128) {
        sGridH[i] = half4(as_type<uchar4>(kIQ3SGrid[i]));
        sX[i]     = half4(*reinterpret_cast<device const float4*>(X + ulong(tok) * p.hidden + i * 4));
    }
    if (tid < 16) sSignMask[tid] = ushort4((tid & 1u) << 15, (tid & 2u) << 14, (tid & 4u) << 13, (tid & 8u) << 12);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK_K;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sc_idx = ib >> 1, sc_sh = (ib & 1) * 4;
    const uint x4_off = (ib * 32 + il * 8) >> 2;
    const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;

    for (uint rr = 0; rr < 8; ++rr) {
        const uint row = r0 + sgid * 8 + rr;
        if (row >= p.ffn_dim) break;
        const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
        device const block_iq3_s* wg = W_gate + row_off;
        device const block_iq3_s* wu = W_up   + row_off;

        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint sb = 0; sb < n_blocks; ++sb) {
            half4 x0 = sX[sb * 64 + x4_off];
            half4 x1 = sX[sb * 64 + x4_off + 1];
            {
                device const block_iq3_s* blk = wg + sb;
                const float db = float(blk->d) * float(1 + 2 * ((blk->scales[sc_idx] >> sc_sh) & 0xFu));
                const uint qh_b = uint(blk->qh[ib]);
                const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                const uint s = uint(blk->signs[ib * 4 + il]);
                half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                g_acc = fma(db, float(dot(w0, x0) + dot(w1, x1)), g_acc);
            }
            {
                device const block_iq3_s* blk = wu + sb;
                const float db = float(blk->d) * float(1 + 2 * ((blk->scales[sc_idx] >> sc_sh) & 0xFu));
                const uint qh_b = uint(blk->qh[ib]);
                const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                const uint s = uint(blk->signs[ib * 4 + il]);
                half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                u_acc = fma(db, float(dot(w0, x0) + dot(w1, x1)), u_acc);
            }
        }
        g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
        if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
    }
}

kernel void moe_exps_gu_r32_iq4_xs(
    device const block_iq4_xs* W_gate  [[buffer(0)]],
    device const block_iq4_xs* W_up    [[buffer(1)]],
    device const float*        X       [[buffer(2)]],
    device const int32_t*      topk_ids[[buffer(3)]],
    device float*              H_exp   [[buffer(4)]],
    constant MoeParams&        p       [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgid                         [[simdgroup_index_in_threadgroup]]) {
    const uint r0  = tgid.x * 32;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (r0 >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half  sIQ4[16];
    threadgroup half4 sX[512];
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    #pragma unroll
    for (uint i = tid; i < 512; i += 128) {
        sX[i] = half4(*reinterpret_cast<device const float4*>(X + ulong(tok) * p.hidden + i * 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK_K;
    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo4 = (ib * 32 + il * 4) >> 2;
    const uint hi4 = (ib * 32 + 16 + il * 4) >> 2;

    for (uint rr = 0; rr < 8; ++rr) {
        const uint row = r0 + sgid * 8 + rr;
        if (row >= p.ffn_dim) break;
        const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
        device const block_iq4_xs* wg = W_gate + row_off;
        device const block_iq4_xs* wu = W_up   + row_off;

        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint sb = 0; sb < n_blocks; ++sb) {
            half4 x_lo = sX[sb * 64 + lo4];
            half4 x_hi = sX[sb * 64 + hi4];
            {
                device const block_iq4_xs* blk = wg + sb;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = float(blk->d) * float(ls - 32);
                const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                g_acc = fma(dl, float(dot(w_lo, x_lo) + dot(w_hi, x_hi)), g_acc);
            }
            {
                device const block_iq4_xs* blk = wu + sb;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = float(blk->d) * float(ls - 32);
                const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                u_acc = fma(dl, float(dot(w_lo, x_lo) + dot(w_hi, x_hi)), u_acc);
            }
        }
        g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
        if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
    }
}

kernel void moe_exps_gu_r32_q8_0(
    device const block_q8_0* W_gate   [[buffer(0)]],
    device const block_q8_0* W_up     [[buffer(1)]],
    device const float*      X        [[buffer(2)]],
    device const int32_t*    topk_ids [[buffer(3)]],
    device float*            H_exp    [[buffer(4)]],
    constant MoeParams&      p        [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lane                        [[thread_index_in_simdgroup]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]]) {
    const uint r0  = tgid.x * 32;
    const uint k   = tgid.y;
    const uint tok = tgid.z;
    if (r0 >= p.ffn_dim || k >= p.top_k || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half4 sX[512];
    #pragma unroll
    for (uint i = tid; i < 512; i += 128) {
        sX[i] = half4(*reinterpret_cast<device const float4*>(X + ulong(tok) * p.hidden + i * 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = uint(topk_ids[tok * p.top_k + k]);
    const uint n_blocks = p.hidden / QK8_0;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    for (uint rr = 0; rr < 8; ++rr) {
        const uint row = r0 + sgid * 8 + rr;
        if (row >= p.ffn_dim) break;
        const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
        device const block_q8_0* wg = W_gate + row_off;
        device const block_q8_0* wu = W_up   + row_off;

        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint ib = blk0; ib < n_blocks; ib += 8) {
            const uint x4 = (ib * 32 + sub) >> 2;
            half4 x0 = sX[x4], x1 = sX[x4 + 1];
            device const ushort* sg = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
            ushort g0 = sg[0], g1 = sg[1], g2 = sg[2], g3 = sg[3];
            half4 wga = half4(int8_t(g0 & 0xFFu), int8_t(g0 >> 8), int8_t(g1 & 0xFFu), int8_t(g1 >> 8));
            half4 wgb = half4(int8_t(g2 & 0xFFu), int8_t(g2 >> 8), int8_t(g3 & 0xFFu), int8_t(g3 >> 8));
            g_acc = fma(float(wg[ib].d), float(dot(wga, x0) + dot(wgb, x1)), g_acc);

            device const ushort* su = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
            ushort u0 = su[0], u1 = su[1], u2 = su[2], u3 = su[3];
            half4 wua = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 wub = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            u_acc = fma(float(wu[ib].d), float(dot(wua, x0) + dot(wub, x1)), u_acc);
        }
        g_acc = simd_sum(g_acc); u_acc = simd_sum(u_acc);
        if (lane == 0) H_exp[(ulong(tok) * p.top_k + k) * p.ffn_dim + row] = silu_f32(g_acc) * u_acc;
    }
}

// ============================================================================
// 3b. ULTRA-LOW-REG Expert-Deduplicated Gate+Up+SwiGLU for MTP=1 Verify (B=2)
//     AND MTP=2/3 Verify (B=3..4) with Threadgroup SRAM LUTs!
// ============================================================================
kernel void moe_exps_gu_dedup_b2_iq3_s(
    device const block_iq3_s* W_gate      [[buffer(0)]],
    device const block_iq3_s* W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeParams&       p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half4   sGridH[512];
    threadgroup ushort4 sSignMask[16];
    load_iq3_s_lut(sgid * 32 + lane, sGridH, sSignMask);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq3_s* wg = W_gate + row_off;
    device const block_iq3_s* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0];
    const uint t0 = f0 / p.top_k;
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0;
    const uint t1 = has2 ? (f1 / p.top_k) : t0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint elem_off = ib * 32 + il * 8;
    const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        const uint x_off = sb * 256 + elem_off;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + ulong(t0) * p.hidden + x_off);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(0), x1b = half4(0);
        if (has2) {
            device const float4* xv1 = reinterpret_cast<device const float4*>(X + ulong(t1) * p.hidden + x_off);
            x1a = half4(xv1[0]); x1b = half4(xv1[1]);
        }
        {
            device const block_iq3_s* blk = wg + sb;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            g0 = fma(db, float(dot(w0, x0a) + dot(w1, x0b)), g0);
            if (has2) g1 = fma(db, float(dot(w0, x1a) + dot(w1, x1b)), g1);
        }
        {
            device const block_iq3_s* blk = wu + sb;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            u0 = fma(db, float(dot(w0, x0a) + dot(w1, x0b)), u0);
            if (has2) u1 = fma(db, float(dot(w0, x1a) + dot(w1, x1b)), u1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (has2) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1;
    }
}

kernel void moe_exps_gu_dedup_b34_iq3_s(
    device const block_iq3_s* W_gate      [[buffer(0)]],
    device const block_iq3_s* W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeParams&       p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half4   sGridH[512];
    threadgroup ushort4 sSignMask[16];
    load_iq3_s_lut(sgid * 32 + lane, sGridH, sSignMask);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq3_s* wg = W_gate + row_off;
    device const block_iq3_s* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0], t0 = f0 / p.top_k;
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0, t1 = h1 ? (f1 / p.top_k) : t0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0, t2 = h2 ? (f2 / p.top_k) : t0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0, t3 = h3 ? (f3 / p.top_k) : t0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint elem_off = ib * 32 + il * 8;
    const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        const uint xo = sb * 256 + elem_off;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + ulong(t0) * p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(0), x1b = half4(0), x2a = half4(0), x2b = half4(0), x3a = half4(0), x3b = half4(0);
        if (h1) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t1) * p.hidden + xo); x1a = half4(xv[0]); x1b = half4(xv[1]); }
        if (h2) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t2) * p.hidden + xo); x2a = half4(xv[0]); x2b = half4(xv[1]); }
        if (h3) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t3) * p.hidden + xo); x3a = half4(xv[0]); x3b = half4(xv[1]); }
        {
            device const block_iq3_s* blk = wg + sb;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            g0 = fma(db, float(dot(w0, x0a) + dot(w1, x0b)), g0);
            if (h1) g1 = fma(db, float(dot(w0, x1a) + dot(w1, x1b)), g1);
            if (h2) g2 = fma(db, float(dot(w0, x2a) + dot(w1, x2b)), g2);
            if (h3) g3 = fma(db, float(dot(w0, x3a) + dot(w1, x3b)), g3);
        }
        {
            device const block_iq3_s* blk = wu + sb;
            const uint8_t sc_b = blk->scales[ib >> 1];
            const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
            const uint qh_b = uint(blk->qh[ib]);
            const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
            const uint s = uint(blk->signs[ib * 4 + il]);
            half4 w0 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
            half4 w1 = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
            u0 = fma(db, float(dot(w0, x0a) + dot(w1, x0b)), u0);
            if (h1) u1 = fma(db, float(dot(w0, x1a) + dot(w1, x1b)), u1);
            if (h2) u2 = fma(db, float(dot(w0, x2a) + dot(w1, x2b)), u2);
            if (h3) u3 = fma(db, float(dot(w0, x3a) + dot(w1, x3b)), u3);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (h1) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1; }
    if (h2) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0) H_exp[ulong(f2) * p.ffn_dim + row] = silu_f32(g2) * u2; }
    if (h3) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0) H_exp[ulong(f3) * p.ffn_dim + row] = silu_f32(g3) * u3; }
}

kernel void moe_exps_gu_dedup_b2_iq4_xs(
    device const block_iq4_xs* W_gate      [[buffer(0)]],
    device const block_iq4_xs* W_up        [[buffer(1)]],
    device const float*        X           [[buffer(2)]],
    device const uint32_t*     exp_offsets [[buffer(3)]],
    device const uint32_t*     sorted_idx  [[buffer(4)]],
    device float*              H_exp       [[buffer(5)]],
    constant MoeParams&        p           [[buffer(6)]],
    device const uint32_t*     tile_work   [[buffer(7)]],
    device const uint32_t*     tile_count  [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq4_xs* wg = W_gate + row_off;
    device const block_iq4_xs* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0], t0 = f0 / p.top_k;
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0, t1 = has2 ? (f1 / p.top_k) : t0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        const uint bx = sb * 256;
        device const float* xs0 = X + ulong(t0) * p.hidden + bx;
        half4 x0l = half4(*reinterpret_cast<device const float4*>(xs0 + lo_off));
        half4 x0h = half4(*reinterpret_cast<device const float4*>(xs0 + hi_off));
        half4 x1l = half4(0), x1h = half4(0);
        if (has2) {
            device const float* xs1 = X + ulong(t1) * p.hidden + bx;
            x1l = half4(*reinterpret_cast<device const float4*>(xs1 + lo_off));
            x1h = half4(*reinterpret_cast<device const float4*>(xs1 + hi_off));
        }
        {
            device const block_iq4_xs* blk = wg + sb;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            g0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), g0);
            if (has2) g1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), g1);
        }
        {
            device const block_iq4_xs* blk = wu + sb;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            u0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), u0);
            if (has2) u1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), u1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (has2) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1;
    }
}

kernel void moe_exps_gu_dedup_b34_iq4_xs(
    device const block_iq4_xs* W_gate      [[buffer(0)]],
    device const block_iq4_xs* W_up        [[buffer(1)]],
    device const float*        X           [[buffer(2)]],
    device const uint32_t*     exp_offsets [[buffer(3)]],
    device const uint32_t*     sorted_idx  [[buffer(4)]],
    device float*              H_exp       [[buffer(5)]],
    constant MoeParams&        p           [[buffer(6)]],
    device const uint32_t*     tile_work   [[buffer(7)]],
    device const uint32_t*     tile_count  [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK_K;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_iq4_xs* wg = W_gate + row_off;
    device const block_iq4_xs* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0], t0 = f0 / p.top_k;
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0, t1 = h1 ? (f1 / p.top_k) : t0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0, t2 = h2 ? (f2 / p.top_k) : t0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0, t3 = h3 ? (f3 / p.top_k) : t0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        const uint bx = sb * 256;
        device const float* xs0 = X + ulong(t0) * p.hidden + bx;
        half4 x0l = half4(*reinterpret_cast<device const float4*>(xs0 + lo_off));
        half4 x0h = half4(*reinterpret_cast<device const float4*>(xs0 + hi_off));
        half4 x1l = half4(0), x1h = half4(0), x2l = half4(0), x2h = half4(0), x3l = half4(0), x3h = half4(0);
        if (h1) { device const float* xs = X + ulong(t1) * p.hidden + bx; x1l = half4(*reinterpret_cast<device const float4*>(xs + lo_off)); x1h = half4(*reinterpret_cast<device const float4*>(xs + hi_off)); }
        if (h2) { device const float* xs = X + ulong(t2) * p.hidden + bx; x2l = half4(*reinterpret_cast<device const float4*>(xs + lo_off)); x2h = half4(*reinterpret_cast<device const float4*>(xs + hi_off)); }
        if (h3) { device const float* xs = X + ulong(t3) * p.hidden + bx; x3l = half4(*reinterpret_cast<device const float4*>(xs + lo_off)); x3h = half4(*reinterpret_cast<device const float4*>(xs + hi_off)); }
        {
            device const block_iq4_xs* blk = wg + sb;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            g0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), g0);
            if (h1) g1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), g1);
            if (h2) g2 = fma(dl, float(dot(wl, x2l) + dot(wh, x2h)), g2);
            if (h3) g3 = fma(dl, float(dot(wl, x3l) + dot(wh, x3h)), g3);
        }
        {
            device const block_iq4_xs* blk = wu + sb;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            u0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), u0);
            if (h1) u1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), u1);
            if (h2) u2 = fma(dl, float(dot(wl, x2l) + dot(wh, x2h)), u2);
            if (h3) u3 = fma(dl, float(dot(wl, x3l) + dot(wh, x3h)), u3);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (h1) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1; }
    if (h2) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0) H_exp[ulong(f2) * p.ffn_dim + row] = silu_f32(g2) * u2; }
    if (h3) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0) H_exp[ulong(f3) * p.ffn_dim + row] = silu_f32(g3) * u3; }
}

kernel void moe_exps_gu_dedup_b2_q8_0(
    device const block_q8_0*  W_gate      [[buffer(0)]],
    device const block_q8_0*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeParams&       p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK8_0;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_q8_0* wg = W_gate + row_off;
    device const block_q8_0* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0], t0 = f0 / p.top_k;
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0, t1 = has2 ? (f1 / p.top_k) : t0;

    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + ulong(t0) * p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(0), x1b = half4(0);
        if (has2) {
            device const float4* xv1 = reinterpret_cast<device const float4*>(X + ulong(t1) * p.hidden + xo);
            x1a = half4(xv1[0]); x1b = half4(xv1[1]);
        }
        {
            const float d = float(wg[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
            ushort s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
            half4 wa = half4(int8_t(s0 & 0xFFu), int8_t(s0 >> 8), int8_t(s1 & 0xFFu), int8_t(s1 >> 8));
            half4 wb = half4(int8_t(s2 & 0xFFu), int8_t(s2 >> 8), int8_t(s3 & 0xFFu), int8_t(s3 >> 8));
            g0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), g0);
            if (has2) g1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), g1);
        }
        {
            const float d = float(wu[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
            ushort s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
            half4 wa = half4(int8_t(s0 & 0xFFu), int8_t(s0 >> 8), int8_t(s1 & 0xFFu), int8_t(s1 >> 8));
            half4 wb = half4(int8_t(s2 & 0xFFu), int8_t(s2 >> 8), int8_t(s3 & 0xFFu), int8_t(s3 >> 8));
            u0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), u0);
            if (has2) u1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), u1);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (has2) {
        g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1;
    }
}

kernel void moe_exps_gu_dedup_b34_q8_0(
    device const block_q8_0*  W_gate      [[buffer(0)]],
    device const block_q8_0*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeParams&       p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.ffn_dim) return;

    const uint n_blocks = p.hidden / QK8_0;
    const ulong row_off = ulong(e) * p.ffn_dim * n_blocks + ulong(row) * n_blocks;
    device const block_q8_0* wg = W_gate + row_off;
    device const block_q8_0* wu = W_up   + row_off;

    const uint f0 = sorted_idx[base + 0], t0 = f0 / p.top_k;
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0, t1 = h1 ? (f1 / p.top_k) : t0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0, t2 = h2 ? (f2 / p.top_k) : t0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0, t3 = h3 ? (f3 / p.top_k) : t0;

    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + ulong(t0) * p.hidden + xo);
        half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
        half4 x1a = half4(0), x1b = half4(0), x2a = half4(0), x2b = half4(0), x3a = half4(0), x3b = half4(0);
        if (h1) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t1) * p.hidden + xo); x1a = half4(xv[0]); x1b = half4(xv[1]); }
        if (h2) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t2) * p.hidden + xo); x2a = half4(xv[0]); x2b = half4(xv[1]); }
        if (h3) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t3) * p.hidden + xo); x3a = half4(xv[0]); x3b = half4(xv[1]); }
        {
            const float d = float(wg[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(wg[ib].qs + sub);
            ushort s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
            half4 wa = half4(int8_t(s0 & 0xFFu), int8_t(s0 >> 8), int8_t(s1 & 0xFFu), int8_t(s1 >> 8));
            half4 wb = half4(int8_t(s2 & 0xFFu), int8_t(s2 >> 8), int8_t(s3 & 0xFFu), int8_t(s3 >> 8));
            g0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), g0);
            if (h1) g1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), g1);
            if (h2) g2 = fma(d, float(dot(wa, x2a) + dot(wb, x2b)), g2);
            if (h3) g3 = fma(d, float(dot(wa, x3a) + dot(wb, x3b)), g3);
        }
        {
            const float d = float(wu[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(wu[ib].qs + sub);
            ushort s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
            half4 wa = half4(int8_t(s0 & 0xFFu), int8_t(s0 >> 8), int8_t(s1 & 0xFFu), int8_t(s1 >> 8));
            half4 wb = half4(int8_t(s2 & 0xFFu), int8_t(s2 >> 8), int8_t(s3 & 0xFFu), int8_t(s3 >> 8));
            u0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), u0);
            if (h1) u1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), u1);
            if (h2) u2 = fma(d, float(dot(wa, x2a) + dot(wb, x2b)), u2);
            if (h3) u3 = fma(d, float(dot(wa, x3a) + dot(wb, x3b)), u3);
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    if (lane == 0) H_exp[ulong(f0) * p.ffn_dim + row] = silu_f32(g0) * u0;
    if (h1) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0) H_exp[ulong(f1) * p.ffn_dim + row] = silu_f32(g1) * u1; }
    if (h2) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0) H_exp[ulong(f2) * p.ffn_dim + row] = silu_f32(g2) * u2; }
    if (h3) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0) H_exp[ulong(f3) * p.ffn_dim + row] = silu_f32(g3) * u3; }
}

// ============================================================================
// 4a. B=1 Ultra-Low-Register 1-row/SG half4 8-Expert Down + Shared Expert Reduce!
//     Uses threadgroup half sIQ4[16] SRAM LUT!
// Grid: (ceil(hidden / 4), n_tok, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_down_reduce_iq4_xs(
    device const block_iq4_xs* W_down_exps  [[buffer(0)]],
    device const block_q8_0*   W_down_shexp [[buffer(1)]],
    device const float*        H_exp        [[buffer(2)]],
    device const float*        H_shexp      [[buffer(3)]],
    device const int32_t*      topk_ids     [[buffer(4)]],
    device const float*        topk_weights [[buffer(5)]],
    device const float*        shexp_gate   [[buffer(6)]],
    device float*              Y            [[buffer(7)]],
    constant MoeParams&        p            [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.x * 4 + sgid;
    const uint tok = tgid.y;
    if (row >= p.hidden || tok >= p.n_tok) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    const ulong exp_stride = ulong(p.hidden) * n_blocks;
    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float lane_total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint e = uint(topk_ids[tok * p.top_k + k]);
        const float w = topk_weights[tok * p.top_k + k];
        device const block_iq4_xs* wb = W_down_exps + e * exp_stride + ulong(row) * n_blocks;
        device const float* xb = H_exp + (ulong(tok) * p.top_k + k) * p.ffn_dim;
        for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
            device const block_iq4_xs* blk = wb + b_idx;
            const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
            const float dl = w * float(blk->d) * float(ls - 32);
            const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
            half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
            half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
            device const float* xsub = xb + b_idx * 256;
            half4 x_lo = half4(*reinterpret_cast<device const float4*>(xsub + lo_off));
            half4 x_hi = half4(*reinterpret_cast<device const float4*>(xsub + hi_off));
            lane_total = fma(dl, float(dot(w_lo, x_lo) + dot(w_hi, x_hi)), lane_total);
        }
    }

    const uint n_blocks_sh = p.ffn_dim / QK8_0;
    const float sh_g = shexp_gate[tok];
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks_sh;
    device const float* xsh = H_shexp + ulong(tok) * p.ffn_dim;
    const uint sub = il * 8;
    for (uint ib8 = ib; ib8 < n_blocks_sh; ib8 += 8) {
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        device const float4* xv = reinterpret_cast<device const float4*>(xsh + ib8 * 32 + sub);
        lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), lane_total);
    }

    float total = simd_sum(lane_total);
    if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
}

kernel void moe_down_reduce_q4_K(
    device const block_q4_K* W_down_exps    [[buffer(0)]],
    device const block_q8_0* W_down_shexp   [[buffer(1)]],
    device const float*      H_exp          [[buffer(2)]],
    device const float*      H_shexp        [[buffer(3)]],
    device const int32_t*    topk_ids       [[buffer(4)]],
    device const float*      topk_weights   [[buffer(5)]],
    device const float*      shexp_gate     [[buffer(6)]],
    device float*            Y              [[buffer(7)]],
    constant MoeParams&      p              [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok = tgid.y;
    if (row >= p.hidden || tok >= p.n_tok) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    const ulong exp_stride = ulong(p.hidden) * n_blocks;
    const uint ib = lane >> 2, il = lane & 3;
    const uint pair_idx = ib >> 1, is_hi = ib & 1;
    const uint q_off = pair_idx * 32 + il * 8;
    const uint elem_off = ib * 32 + il * 8;

    float lane_total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint e = uint(topk_ids[tok * p.top_k + k]);
        const float w = topk_weights[tok * p.top_k + k];
        device const block_q4_K* wb = W_down_exps + e * exp_stride + ulong(row) * n_blocks;
        device const float* xb = H_exp + (ulong(tok) * p.top_k + k) * p.ffn_dim;
        for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
            device const block_q4_K* blk = wb + b_idx;
            uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
            const half d1 = blk->d * half(sc); const half m1 = blk->dmin * half(m);
            device const uint8_t* qp = blk->qs + q_off;
            half4 w0, w1;
            if (is_hi == 0) { w0 = half4(qp[0]&0xF, qp[1]&0xF, qp[2]&0xF, qp[3]&0xF); w1 = half4(qp[4]&0xF, qp[5]&0xF, qp[6]&0xF, qp[7]&0xF); }
            else            { w0 = half4(qp[0]>>4,  qp[1]>>4,  qp[2]>>4,  qp[3]>>4);  w1 = half4(qp[4]>>4,  qp[5]>>4,  qp[6]>>4,  qp[7]>>4); }
            w0 = fma(w0, d1, -m1); w1 = fma(w1, d1, -m1);
            device const float4* xv = reinterpret_cast<device const float4*>(xb + b_idx * 256 + elem_off);
            lane_total = fma(w, float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), lane_total);
        }
    }

    const uint n_blocks_sh = p.ffn_dim / QK8_0;
    const float sh_g = shexp_gate[tok];
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks_sh;
    device const float* xsh = H_shexp + ulong(tok) * p.ffn_dim;
    const uint sub = il * 8;
    for (uint ib8 = ib; ib8 < n_blocks_sh; ib8 += 8) {
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        device const float4* xv = reinterpret_cast<device const float4*>(xsh + ib8 * 32 + sub);
        lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), lane_total);
    }

    float total = simd_sum(lane_total);
    if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
}

kernel void moe_down_reduce_q8_0(
    device const block_q8_0* W_down_exps    [[buffer(0)]],
    device const block_q8_0* W_down_shexp   [[buffer(1)]],
    device const float*      H_exp          [[buffer(2)]],
    device const float*      H_shexp        [[buffer(3)]],
    device const int32_t*    topk_ids       [[buffer(4)]],
    device const float*      topk_weights   [[buffer(5)]],
    device const float*      shexp_gate     [[buffer(6)]],
    device float*            Y              [[buffer(7)]],
    constant MoeParams&      p              [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok = tgid.y;
    if (row >= p.hidden || tok >= p.n_tok) return;

    const uint n_blocks = p.ffn_dim / QK8_0;
    const ulong exp_stride = ulong(p.hidden) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float lane_total = 0.0f;
    for (uint k = 0; k < p.top_k; ++k) {
        const uint e = uint(topk_ids[tok * p.top_k + k]);
        const float w = topk_weights[tok * p.top_k + k];
        device const block_q8_0* wb = W_down_exps + e * exp_stride + ulong(row) * n_blocks;
        device const float* xb = H_exp + (ulong(tok) * p.top_k + k) * p.ffn_dim;
        for (uint ib8 = blk0; ib8 < n_blocks; ib8 += 8) {
            device const ushort* s = reinterpret_cast<device const ushort*>(wb[ib8].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            device const float4* xv = reinterpret_cast<device const float4*>(xb + ib8 * 32 + sub);
            lane_total = fma(w * float(wb[ib8].d), float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), lane_total);
        }
    }

    const float sh_g = shexp_gate[tok];
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks;
    device const float* xsh = H_shexp + ulong(tok) * p.ffn_dim;
    for (uint ib8 = blk0; ib8 < n_blocks; ib8 += 8) {
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        device const float4* xv = reinterpret_cast<device const float4*>(xsh + ib8 * 32 + sub);
        lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), lane_total);
    }

    float total = simd_sum(lane_total);
    if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
}

// ============================================================================
// 4a-r16. 16-rows/TG (4 rows/SG) MoE Down + Shared Expert Reduce for B=2..4!
//         Stages ALL 8 expert H_exp (8 KB) + H_shexp (1 KB) into 9 KB TG SRAM
//         ONCE across 16 rows -> 4x fewer H reads & zero float->half repeats!
// Grid: (ceil(hidden / 16), n_tok, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_down_r16_iq4_xs(
    device const block_iq4_xs* W_down_exps  [[buffer(0)]],
    device const block_q8_0*   W_down_shexp [[buffer(1)]],
    device const float*        H_exp        [[buffer(2)]],
    device const float*        H_shexp      [[buffer(3)]],
    device const int32_t*      topk_ids     [[buffer(4)]],
    device const float*        topk_weights [[buffer(5)]],
    device const float*        shexp_gate   [[buffer(6)]],
    device float*              Y            [[buffer(7)]],
    constant MoeParams&        p            [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = tgid.x * 16, tok = tgid.y;
    if (r0 >= p.hidden || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half  sIQ4[16];
    threadgroup half4 sH[9 * 128];
    threadgroup uint  sIds[8];
    threadgroup float sW[8];
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    if (tid < 8) {
        sIds[tid] = uint(topk_ids[tok * 8 + tid]);
        sW[tid]   = topk_weights[tok * 8 + tid];
    }
    device const float4* hexp_tok = reinterpret_cast<device const float4*>(H_exp + ulong(tok) * 8 * 512);
    #pragma unroll
    for (uint i = tid; i < 8 * 128; i += 128) sH[i] = half4(hexp_tok[i]);
    device const float4* hsh_tok = reinterpret_cast<device const float4*>(H_shexp + ulong(tok) * 512);
    sH[8 * 128 + tid] = half4(hsh_tok[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong exp_stride = ulong(p.hidden) * 2u;
    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo4 = (ib * 32 + il * 4) >> 2;
    const uint hi4 = (ib * 32 + 16 + il * 4) >> 2;
    const uint sub = il * 8;
    const float sh_g = shexp_gate[tok];

    for (uint rr = 0; rr < 4; ++rr) {
        const uint row = r0 + sgid * 4 + rr;
        if (row >= p.hidden) break;
        float lane_total = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            const uint e = sIds[k];
            const float w = sW[k];
            device const block_iq4_xs* wb = W_down_exps + e * exp_stride + ulong(row) * 2u;
            #pragma unroll
            for (uint b_idx = 0; b_idx < 2; ++b_idx) {
                device const block_iq4_xs* blk = wb + b_idx;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = w * float(blk->d) * float(ls - 32);
                const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                const uint sh_off = k * 128 + b_idx * 64;
                lane_total = fma(dl, float(dot(w_lo, sH[sh_off + lo4]) + dot(w_hi, sH[sh_off + hi4])), lane_total);
            }
        }
        device const block_q8_0* wsh = W_down_shexp + ulong(row) * 16u;
        for (uint ib8 = ib; ib8 < 16u; ib8 += 8) {
            device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            const uint x4 = 8 * 128 + ((ib8 * 32 + sub) >> 2);
            lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, sH[x4]) + dot(w1, sH[x4 + 1])), lane_total);
        }
        float total = simd_sum(lane_total);
        if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
    }
}

kernel void moe_down_r16_q4_K(
    device const block_q4_K* W_down_exps    [[buffer(0)]],
    device const block_q8_0* W_down_shexp   [[buffer(1)]],
    device const float*      H_exp          [[buffer(2)]],
    device const float*      H_shexp        [[buffer(3)]],
    device const int32_t*    topk_ids       [[buffer(4)]],
    device const float*      topk_weights   [[buffer(5)]],
    device const float*      shexp_gate     [[buffer(6)]],
    device float*            Y              [[buffer(7)]],
    constant MoeParams&      p              [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = tgid.x * 16, tok = tgid.y;
    if (r0 >= p.hidden || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half4 sH[9 * 128];
    threadgroup uint  sIds[8];
    threadgroup float sW[8];
    if (tid < 8) { sIds[tid] = uint(topk_ids[tok * 8 + tid]); sW[tid] = topk_weights[tok * 8 + tid]; }
    device const float4* hexp_tok = reinterpret_cast<device const float4*>(H_exp + ulong(tok) * 8 * 512);
    #pragma unroll
    for (uint i = tid; i < 8 * 128; i += 128) sH[i] = half4(hexp_tok[i]);
    device const float4* hsh_tok = reinterpret_cast<device const float4*>(H_shexp + ulong(tok) * 512);
    sH[8 * 128 + tid] = half4(hsh_tok[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong exp_stride = ulong(p.hidden) * 2u;
    const uint ib = lane >> 2, il = lane & 3;
    const uint pair_idx = ib >> 1, is_hi = ib & 1;
    const uint q_off = pair_idx * 32 + il * 8;
    const uint elem4 = (ib * 32 + il * 8) >> 2;
    const uint sub = il * 8;
    const float sh_g = shexp_gate[tok];

    for (uint rr = 0; rr < 4; ++rr) {
        const uint row = r0 + sgid * 4 + rr;
        if (row >= p.hidden) break;
        float lane_total = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            const uint e = sIds[k]; const float w = sW[k];
            device const block_q4_K* wb = W_down_exps + e * exp_stride + ulong(row) * 2u;
            #pragma unroll
            for (uint b_idx = 0; b_idx < 2; ++b_idx) {
                device const block_q4_K* blk = wb + b_idx;
                uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
                const half d1 = blk->d * half(sc); const half m1 = blk->dmin * half(m);
                device const uint8_t* qp = blk->qs + q_off;
                half4 w0, w1;
                if (is_hi == 0) { w0 = half4(qp[0]&0xF, qp[1]&0xF, qp[2]&0xF, qp[3]&0xF); w1 = half4(qp[4]&0xF, qp[5]&0xF, qp[6]&0xF, qp[7]&0xF); }
                else            { w0 = half4(qp[0]>>4,  qp[1]>>4,  qp[2]>>4,  qp[3]>>4);  w1 = half4(qp[4]>>4,  qp[5]>>4,  qp[6]>>4,  qp[7]>>4); }
                w0 = fma(w0, d1, -m1); w1 = fma(w1, d1, -m1);
                const uint sh_off = k * 128 + b_idx * 64 + elem4;
                lane_total = fma(w, float(dot(w0, sH[sh_off]) + dot(w1, sH[sh_off + 1])), lane_total);
            }
        }
        device const block_q8_0* wsh = W_down_shexp + ulong(row) * 16u;
        for (uint ib8 = ib; ib8 < 16u; ib8 += 8) {
            device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            const uint x4 = 8 * 128 + ((ib8 * 32 + sub) >> 2);
            lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, sH[x4]) + dot(w1, sH[x4 + 1])), lane_total);
        }
        float total = simd_sum(lane_total);
        if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
    }
}

kernel void moe_down_r16_q8_0(
    device const block_q8_0* W_down_exps    [[buffer(0)]],
    device const block_q8_0* W_down_shexp   [[buffer(1)]],
    device const float*      H_exp          [[buffer(2)]],
    device const float*      H_shexp        [[buffer(3)]],
    device const int32_t*    topk_ids       [[buffer(4)]],
    device const float*      topk_weights   [[buffer(5)]],
    device const float*      shexp_gate     [[buffer(6)]],
    device float*            Y              [[buffer(7)]],
    constant MoeParams&      p              [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = tgid.x * 16, tok = tgid.y;
    if (r0 >= p.hidden || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half4 sH[9 * 128];
    threadgroup uint  sIds[8];
    threadgroup float sW[8];
    if (tid < 8) { sIds[tid] = uint(topk_ids[tok * 8 + tid]); sW[tid] = topk_weights[tok * 8 + tid]; }
    device const float4* hexp_tok = reinterpret_cast<device const float4*>(H_exp + ulong(tok) * 8 * 512);
    #pragma unroll
    for (uint i = tid; i < 8 * 128; i += 128) sH[i] = half4(hexp_tok[i]);
    device const float4* hsh_tok = reinterpret_cast<device const float4*>(H_shexp + ulong(tok) * 512);
    sH[8 * 128 + tid] = half4(hsh_tok[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong exp_stride = ulong(p.hidden) * 16u;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    const float sh_g = shexp_gate[tok];

    for (uint rr = 0; rr < 4; ++rr) {
        const uint row = r0 + sgid * 4 + rr;
        if (row >= p.hidden) break;
        float lane_total = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            const uint e = sIds[k]; const float w = sW[k];
            device const block_q8_0* wb = W_down_exps + e * exp_stride + ulong(row) * 16u;
            for (uint ib8 = blk0; ib8 < 16u; ib8 += 8) {
                device const ushort* s = reinterpret_cast<device const ushort*>(wb[ib8].qs + sub);
                ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
                half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
                half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
                const uint x4 = k * 128 + ((ib8 * 32 + sub) >> 2);
                lane_total = fma(w * float(wb[ib8].d), float(dot(w0, sH[x4]) + dot(w1, sH[x4 + 1])), lane_total);
            }
        }
        device const block_q8_0* wsh = W_down_shexp + ulong(row) * 16u;
        for (uint ib8 = blk0; ib8 < 16u; ib8 += 8) {
            device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib8].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            const uint x4 = 8 * 128 + ((ib8 * 32 + sub) >> 2);
            lane_total = fma(sh_g * float(wsh[ib8].d), float(dot(w0, sH[x4]) + dot(w1, sH[x4 + 1])), lane_total);
        }
        float total = simd_sum(lane_total);
        if (lane == 0) Y[ulong(tok) * p.hidden + row] = total;
    }
}

// ============================================================================
// 4b. Expert-Deduplicated MoE Down for MTP Verify (B = 2, 3, 4)!
//     Reads each unique active expert's W_down ONCE across all tokens selecting it,
//     writes weighted Y_exp[flat_idx, row], then moe_down_shexp_reduce_b{2,3,4}
//     reads W_down_shexp ONCE and sums all 8 experts from L2!
// Grid: (ceil(hidden / 4), n_tok * top_k, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void moe_exps_down_dedup_b2_iq4_xs(
    device const block_iq4_xs* W_down_exps  [[buffer(0)]],
    device const float*        H_exp        [[buffer(1)]],
    device const float*        topk_weights [[buffer(2)]],
    device const uint32_t*     exp_offsets  [[buffer(3)]],
    device const uint32_t*     sorted_idx   [[buffer(4)]],
    device float*              Y_exp        [[buffer(5)]],
    constant MoeParams&        p            [[buffer(6)]],
    device const uint32_t*     tile_work    [[buffer(7)]],
    device const uint32_t*     tile_count   [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    device const block_iq4_xs* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_iq4_xs* blk = wb + b_idx;
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
        const float dl = float(blk->d) * float(ls - 32);
        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);

        device const float* xs0 = H_exp + ulong(f0) * p.ffn_dim + b_idx * 256;
        a0 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs0 + lo_off)))
                         + dot(wh, half4(*reinterpret_cast<device const float4*>(xs0 + hi_off)))), a0);
        if (has2) {
            device const float* xs1 = H_exp + ulong(f1) * p.ffn_dim + b_idx * 256;
            a1 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs1 + lo_off)))
                             + dot(wh, half4(*reinterpret_cast<device const float4*>(xs1 + hi_off)))), a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (has2) {
        a1 = simd_sum(a1);
        if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1];
    }
}

kernel void moe_exps_down_dedup_b34_iq4_xs(
    device const block_iq4_xs* W_down_exps  [[buffer(0)]],
    device const float*        H_exp        [[buffer(1)]],
    device const float*        topk_weights [[buffer(2)]],
    device const uint32_t*     exp_offsets  [[buffer(3)]],
    device const uint32_t*     sorted_idx   [[buffer(4)]],
    device float*              Y_exp        [[buffer(5)]],
    constant MoeParams&        p            [[buffer(6)]],
    device const uint32_t*     tile_work    [[buffer(7)]],
    device const uint32_t*     tile_count   [[buffer(8)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    threadgroup half sIQ4[16];
    const uint tid = sgid * 32 + lane;
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    device const block_iq4_xs* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_iq4_xs* blk = wb + b_idx;
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
        const float dl = float(blk->d) * float(ls - 32);
        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);

        device const float* xs0 = H_exp + ulong(f0) * p.ffn_dim + b_idx * 256;
        a0 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs0 + lo_off)))
                         + dot(wh, half4(*reinterpret_cast<device const float4*>(xs0 + hi_off)))), a0);
        if (h1) { device const float* xs = H_exp + ulong(f1) * p.ffn_dim + b_idx * 256;
            a1 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs + lo_off))) + dot(wh, half4(*reinterpret_cast<device const float4*>(xs + hi_off)))), a1); }
        if (h2) { device const float* xs = H_exp + ulong(f2) * p.ffn_dim + b_idx * 256;
            a2 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs + lo_off))) + dot(wh, half4(*reinterpret_cast<device const float4*>(xs + hi_off)))), a2); }
        if (h3) { device const float* xs = H_exp + ulong(f3) * p.ffn_dim + b_idx * 256;
            a3 = fma(dl, float(dot(wl, half4(*reinterpret_cast<device const float4*>(xs + lo_off))) + dot(wh, half4(*reinterpret_cast<device const float4*>(xs + hi_off)))), a3); }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (h1) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1]; }
    if (h2) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(f2) * p.hidden + row] = a2 * topk_weights[f2]; }
    if (h3) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(f3) * p.hidden + row] = a3 * topk_weights[f3]; }
}

kernel void moe_exps_down_dedup_b2_q4_K(
    device const block_q4_K* W_down_exps  [[buffer(0)]],
    device const float*      H_exp        [[buffer(1)]],
    device const float*      topk_weights [[buffer(2)]],
    device const uint32_t*   exp_offsets  [[buffer(3)]],
    device const uint32_t*   sorted_idx   [[buffer(4)]],
    device float*            Y_exp        [[buffer(5)]],
    constant MoeParams&      p            [[buffer(6)]],
    device const uint32_t*   tile_work    [[buffer(7)]],
    device const uint32_t*   tile_count   [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    device const block_q4_K* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint pair_idx = ib >> 1, is_hi = ib & 1;
    const uint q_off = pair_idx * 32 + il * 8;
    const uint elem_off = ib * 32 + il * 8;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_q4_K* blk = wb + b_idx;
        uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
        const half d1 = blk->d * half(sc); const half m1 = blk->dmin * half(m);
        device const uint8_t* qp = blk->qs + q_off;
        half4 w0, w1;
        if (is_hi == 0) { w0 = half4(qp[0]&0xF, qp[1]&0xF, qp[2]&0xF, qp[3]&0xF); w1 = half4(qp[4]&0xF, qp[5]&0xF, qp[6]&0xF, qp[7]&0xF); }
        else            { w0 = half4(qp[0]>>4,  qp[1]>>4,  qp[2]>>4,  qp[3]>>4);  w1 = half4(qp[4]>>4,  qp[5]>>4,  qp[6]>>4,  qp[7]>>4); }
        w0 = fma(w0, d1, -m1); w1 = fma(w1, d1, -m1);
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_exp + ulong(f0) * p.ffn_dim + b_idx * 256 + elem_off);
        a0 += float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1])));
        if (has2) {
            device const float4* xv1 = reinterpret_cast<device const float4*>(H_exp + ulong(f1) * p.ffn_dim + b_idx * 256 + elem_off);
            a1 += float(dot(w0, half4(xv1[0])) + dot(w1, half4(xv1[1])));
        }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (has2) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1]; }
}

kernel void moe_exps_down_dedup_b34_q4_K(
    device const block_q4_K* W_down_exps  [[buffer(0)]],
    device const float*      H_exp        [[buffer(1)]],
    device const float*      topk_weights [[buffer(2)]],
    device const uint32_t*   exp_offsets  [[buffer(3)]],
    device const uint32_t*   sorted_idx   [[buffer(4)]],
    device float*            Y_exp        [[buffer(5)]],
    constant MoeParams&      p            [[buffer(6)]],
    device const uint32_t*   tile_work    [[buffer(7)]],
    device const uint32_t*   tile_count   [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK_K;
    device const block_q4_K* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0;

    const uint ib = lane >> 2, il = lane & 3;
    const uint pair_idx = ib >> 1, is_hi = ib & 1;
    const uint q_off = pair_idx * 32 + il * 8;
    const uint elem_off = ib * 32 + il * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_q4_K* blk = wb + b_idx;
        uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
        const half d1 = blk->d * half(sc); const half m1 = blk->dmin * half(m);
        device const uint8_t* qp = blk->qs + q_off;
        half4 w0, w1;
        if (is_hi == 0) { w0 = half4(qp[0]&0xF, qp[1]&0xF, qp[2]&0xF, qp[3]&0xF); w1 = half4(qp[4]&0xF, qp[5]&0xF, qp[6]&0xF, qp[7]&0xF); }
        else            { w0 = half4(qp[0]>>4,  qp[1]>>4,  qp[2]>>4,  qp[3]>>4);  w1 = half4(qp[4]>>4,  qp[5]>>4,  qp[6]>>4,  qp[7]>>4); }
        w0 = fma(w0, d1, -m1); w1 = fma(w1, d1, -m1);
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_exp + ulong(f0) * p.ffn_dim + b_idx * 256 + elem_off);
        a0 += float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1])));
        if (h1) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f1) * p.ffn_dim + b_idx * 256 + elem_off); a1 += float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))); }
        if (h2) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f2) * p.ffn_dim + b_idx * 256 + elem_off); a2 += float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))); }
        if (h3) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f3) * p.ffn_dim + b_idx * 256 + elem_off); a3 += float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))); }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (h1) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1]; }
    if (h2) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(f2) * p.hidden + row] = a2 * topk_weights[f2]; }
    if (h3) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(f3) * p.hidden + row] = a3 * topk_weights[f3]; }
}

kernel void moe_exps_down_dedup_b2_q8_0(
    device const block_q8_0* W_down_exps  [[buffer(0)]],
    device const float*      H_exp        [[buffer(1)]],
    device const float*      topk_weights [[buffer(2)]],
    device const uint32_t*   exp_offsets  [[buffer(3)]],
    device const uint32_t*   sorted_idx   [[buffer(4)]],
    device float*            Y_exp        [[buffer(5)]],
    constant MoeParams&      p            [[buffer(6)]],
    device const uint32_t*   tile_work    [[buffer(7)]],
    device const uint32_t*   tile_count   [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK8_0;
    device const block_q8_0* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool has2 = (cnt > 1);
    const uint f1 = has2 ? sorted_idx[base + 1] : f0;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d = float(wb[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(wb[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_exp + ulong(f0) * p.ffn_dim + xo);
        a0 = fma(d, float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1]))), a0);
        if (has2) {
            device const float4* xv1 = reinterpret_cast<device const float4*>(H_exp + ulong(f1) * p.ffn_dim + xo);
            a1 = fma(d, float(dot(w0, half4(xv1[0])) + dot(w1, half4(xv1[1]))), a1);
        }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (has2) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1]; }
}

kernel void moe_exps_down_dedup_b34_q8_0(
    device const block_q8_0* W_down_exps  [[buffer(0)]],
    device const float*      H_exp        [[buffer(1)]],
    device const float*      topk_weights [[buffer(2)]],
    device const uint32_t*   exp_offsets  [[buffer(3)]],
    device const uint32_t*   sorted_idx   [[buffer(4)]],
    device float*            Y_exp        [[buffer(5)]],
    constant MoeParams&      p            [[buffer(6)]],
    device const uint32_t*   tile_work    [[buffer(7)]],
    device const uint32_t*   tile_count   [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16;
    const uint base = packed & 0xFFFFu;
    const uint cnt = exp_offsets[e + 1] - base;
    const uint row = tgid.x * 4 + sgid;
    if (row >= p.hidden) return;

    const uint n_blocks = p.ffn_dim / QK8_0;
    device const block_q8_0* wb = W_down_exps + ulong(e) * p.hidden * n_blocks + ulong(row) * n_blocks;
    const uint f0 = sorted_idx[base + 0];
    const bool h1 = (cnt > 1), h2 = (cnt > 2), h3 = (cnt > 3);
    const uint f1 = h1 ? sorted_idx[base + 1] : f0;
    const uint f2 = h2 ? sorted_idx[base + 2] : f0;
    const uint f3 = h3 ? sorted_idx[base + 3] : f0;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d = float(wb[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(wb[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_exp + ulong(f0) * p.ffn_dim + xo);
        a0 = fma(d, float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1]))), a0);
        if (h1) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f1) * p.ffn_dim + xo); a1 = fma(d, float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), a1); }
        if (h2) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f2) * p.ffn_dim + xo); a2 = fma(d, float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), a2); }
        if (h3) { device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(f3) * p.ffn_dim + xo); a3 = fma(d, float(dot(w0, half4(xv[0])) + dot(w1, half4(xv[1]))), a3); }
    }
    a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(f0) * p.hidden + row] = a0 * topk_weights[f0];
    if (h1) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(f1) * p.hidden + row] = a1 * topk_weights[f1]; }
    if (h2) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(f2) * p.hidden + row] = a2 * topk_weights[f2]; }
    if (h3) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(f3) * p.hidden + row] = a3 * topk_weights[f3]; }
}

// ============================================================================
// 4c. Fused Shared-Expert Down + 8-Expert L2 Sum Reduction (B = 2, 3, 4)!
//     Reads W_down_shexp ONCE across all B tokens!
// Grid: (ceil(hidden / 4), 1, 1), Threadgroup: (32, 4, 1).
// ============================================================================
inline float sum_8_yexp(device const float* Y_exp, uint tok, uint hidden, uint row) {
    const ulong base = ulong(tok) * 8u * hidden + row;
    return Y_exp[base + 0 * hidden] + Y_exp[base + 1 * hidden] +
           Y_exp[base + 2 * hidden] + Y_exp[base + 3 * hidden] +
           Y_exp[base + 4 * hidden] + Y_exp[base + 5 * hidden] +
           Y_exp[base + 6 * hidden] + Y_exp[base + 7 * hidden];
}

kernel void moe_down_shexp_reduce_b2(
    device const block_q8_0* W_down_shexp [[buffer(0)]],
    device const float*      H_shexp      [[buffer(1)]],
    device const float*      Y_exp        [[buffer(2)]],
    device const float*      shexp_gate   [[buffer(3)]],
    device float*            Y            [[buffer(4)]],
    constant MoeParams&      p            [[buffer(5)]],
    uint  tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    if (row >= p.hidden) return;
    const uint n_blocks = p.ffn_dim / QK8_0;
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d = float(wsh[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_shexp + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(H_shexp + p.ffn_dim + xo);
        a0 = fma(d, float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1]))), a0);
        a1 = fma(d, float(dot(w0, half4(xv1[0])) + dot(w1, half4(xv1[1]))), a1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0) {
        Y[row] = sum_8_yexp(Y_exp, 0, p.hidden, row) + shexp_gate[0] * a0;
        Y[p.hidden + row] = sum_8_yexp(Y_exp, 1, p.hidden, row) + shexp_gate[1] * a1;
    }
}

kernel void moe_down_shexp_reduce_b3(
    device const block_q8_0* W_down_shexp [[buffer(0)]],
    device const float*      H_shexp      [[buffer(1)]],
    device const float*      Y_exp        [[buffer(2)]],
    device const float*      shexp_gate   [[buffer(3)]],
    device float*            Y            [[buffer(4)]],
    constant MoeParams&      p            [[buffer(5)]],
    uint  tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    if (row >= p.hidden) return;
    const uint n_blocks = p.ffn_dim / QK8_0;
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d = float(wsh[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_shexp + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(H_shexp + p.ffn_dim + xo);
        device const float4* xv2 = reinterpret_cast<device const float4*>(H_shexp + 2 * p.ffn_dim + xo);
        a0 = fma(d, float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1]))), a0);
        a1 = fma(d, float(dot(w0, half4(xv1[0])) + dot(w1, half4(xv1[1]))), a1);
        a2 = fma(d, float(dot(w0, half4(xv2[0])) + dot(w1, half4(xv2[1]))), a2);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
    if (lane == 0) {
        Y[row] = sum_8_yexp(Y_exp, 0, p.hidden, row) + shexp_gate[0] * a0;
        Y[p.hidden + row] = sum_8_yexp(Y_exp, 1, p.hidden, row) + shexp_gate[1] * a1;
        Y[2 * p.hidden + row] = sum_8_yexp(Y_exp, 2, p.hidden, row) + shexp_gate[2] * a2;
    }
}

kernel void moe_down_shexp_reduce_b4(
    device const block_q8_0* W_down_shexp [[buffer(0)]],
    device const float*      H_shexp      [[buffer(1)]],
    device const float*      Y_exp        [[buffer(2)]],
    device const float*      shexp_gate   [[buffer(3)]],
    device float*            Y            [[buffer(4)]],
    constant MoeParams&      p            [[buffer(5)]],
    uint  tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    if (row >= p.hidden) return;
    const uint n_blocks = p.ffn_dim / QK8_0;
    device const block_q8_0* wsh = W_down_shexp + ulong(row) * n_blocks;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d = float(wsh[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(wsh[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(H_shexp + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(H_shexp + p.ffn_dim + xo);
        device const float4* xv2 = reinterpret_cast<device const float4*>(H_shexp + 2 * p.ffn_dim + xo);
        device const float4* xv3 = reinterpret_cast<device const float4*>(H_shexp + 3 * p.ffn_dim + xo);
        a0 = fma(d, float(dot(w0, half4(xv0[0])) + dot(w1, half4(xv0[1]))), a0);
        a1 = fma(d, float(dot(w0, half4(xv1[0])) + dot(w1, half4(xv1[1]))), a1);
        a2 = fma(d, float(dot(w0, half4(xv2[0])) + dot(w1, half4(xv2[1]))), a2);
        a3 = fma(d, float(dot(w0, half4(xv3[0])) + dot(w1, half4(xv3[1]))), a3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        Y[row] = sum_8_yexp(Y_exp, 0, p.hidden, row) + shexp_gate[0] * a0;
        Y[p.hidden + row] = sum_8_yexp(Y_exp, 1, p.hidden, row) + shexp_gate[1] * a1;
        Y[2 * p.hidden + row] = sum_8_yexp(Y_exp, 2, p.hidden, row) + shexp_gate[2] * a2;
        Y[3 * p.hidden + row] = sum_8_yexp(Y_exp, 3, p.hidden, row) + shexp_gate[3] * a3;
    }
}
