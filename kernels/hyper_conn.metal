#include "common.metal"

struct HcParams {
    uint hidden;     // 2048
    uint hc;         // 4
    uint low_rank;   // 256
    uint n_tok;
    float eps;       // 1e-6f
};

// Replicates token embedding [n_tok, 2048] into 4 identical HC streams [n_tok, 4, 2048].
kernel void hc_init_broadcast(
    device const float* embd    [[buffer(0)]],
    device float*       res_hc  [[buffer(1)]],
    constant HcParams&  p       [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= p.hidden || tok >= p.n_tok) return;
    const float v = embd[ulong(tok) * p.hidden + d];
    device float* dst = res_hc + ulong(tok) * (p.hc * p.hidden);
    for (uint s = 0; s < p.hc; ++s) {
        dst[s * p.hidden + d] = v;
    }
}

// Per-stream grouped RMSNorm over [n_tok, hc, hidden] multiplied by w_norm [hc, hidden].
// Grid: (hc, n_tok, 1), Threadgroup: (256, 1, 1) -> 8 SIMDgroups.
kernel void hc_grouped_rmsnorm(
    device const float* x       [[buffer(0)]],  // [n_tok, hc, hidden]
    device const float* w_norm  [[buffer(1)]],  // [hc, hidden]
    device float*       xn      [[buffer(2)]],  // [n_tok, hc * hidden]
    constant HcParams&  p       [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint tok = tgid.y;
    if (s >= p.hc || tok >= p.n_tok) return;

    const ulong base = (ulong(tok) * p.hc + s) * p.hidden;
    device const float4* xv = reinterpret_cast<device const float4*>(x + base);
    const uint n4 = p.hidden / 4;

    float sum_sq = 0.0f;
    for (uint i = tid; i < n4; i += 256) {
        float4 v = xv[i];
        sum_sq += dot(v, v);
    }
    float sg_s = simd_sum(sum_sq);
    threadgroup float shared_sum[8];
    if (lane == 0) shared_sum[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3] +
                shared_sum[4] + shared_sum[5] + shared_sum[6] + shared_sum[7];
    const float inv_rms = rsqrt(tot / float(p.hidden) + p.eps);

    device const float4* wv = reinterpret_cast<device const float4*>(w_norm + ulong(s) * p.hidden);
    device float4* ov = reinterpret_cast<device float4*>(xn + base);
    for (uint i = tid; i < n4; i += 256) {
        ov[i] = xv[i] * inv_rms * wv[i];
    }
}

// Splits lo_inject [n_tok, low_rank + hc] (already scaled by 1/hc):
// applies SiLU to first `low_rank` cols -> lo_out [n_tok, low_rank],
// and copies last `hc` cols -> inject_out [n_tok, hc].
// If has_inject == 0 (for output_hc_down [n_tok, low_rank]), only applies SiLU in-place.
kernel void hc_down_silu_split(
    device const float* lo_inject  [[buffer(0)]],
    device float*       lo_out     [[buffer(1)]],
    device float*       inject_out [[buffer(2)]],
    constant HcParams&  p          [[buffer(3)]],
    constant uint&      has_inject [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint tok = gid.y;
    const uint stride = p.low_rank + (has_inject ? p.hc : 0);
    if (col >= stride || tok >= p.n_tok) return;

    const float v = lo_inject[ulong(tok) * stride + col];
    if (col < p.low_rank) {
        lo_out[ulong(tok) * p.low_rank + col] = silu_f32(v);
    } else if (has_inject) {
        inject_out[ulong(tok) * p.hc + (col - p.low_rank)] = v;
    }
}

// Fused HC pre-mix (float4 vectorized!): mixed[tok, d] = (1 / hc) * sum_s (xn[tok, s, d] * sigmoid(gate[tok, s, d]))
// Grid: (hidden / 4, n_tok, 1)
kernel void hc_pre_gated_mean(
    device const float* xn     [[buffer(0)]],  // [n_tok, hc, hidden]
    device const float* gate   [[buffer(1)]],  // [n_tok, hc, hidden]
    device float*       mixed  [[buffer(2)]],  // [n_tok, hidden]
    constant HcParams&  p      [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint d4 = gid.x;
    const uint tok = gid.y;
    const uint n4 = p.hidden / 4;
    if (d4 >= n4 || tok >= p.n_tok) return;

    const ulong base = ulong(tok) * (p.hc * p.hidden);
    float4 acc = float4(0.0f);
    for (uint s = 0; s < p.hc; ++s) {
        const ulong off = base + s * p.hidden;
        float4 xv = reinterpret_cast<device const float4*>(xn + off)[d4];
        float4 gv = reinterpret_cast<device const float4*>(gate + off)[d4];
        float4 sg = 1.0f / (1.0f + exp(-gv));
        acc = fma(xv, sg, acc);
    }
    reinterpret_cast<device float4*>(mixed + ulong(tok) * p.hidden)[d4] = acc * (1.0f / float(p.hc));
}

// Fused HC post-combine (float4 vectorized!): res_hc[tok, s, d] += block_out[tok, d] * (2.0 * sigmoid(inject[tok, s]))
// Grid: (hidden / 4, n_tok, 1)
kernel void hc_post_combine(
    device float*       res_hc    [[buffer(0)]],  // [n_tok, hc, hidden] (in-place)
    device const float* block_out [[buffer(1)]],  // [n_tok, hidden]
    device const float* inject    [[buffer(2)]],  // [n_tok, hc]
    constant HcParams&  p         [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]) {
    const uint d4 = gid.x;
    const uint tok = gid.y;
    const uint n4 = p.hidden / 4;
    if (d4 >= n4 || tok >= p.n_tok) return;

    const float4 b = reinterpret_cast<device const float4*>(block_out + ulong(tok) * p.hidden)[d4];
    device float* dst = res_hc + ulong(tok) * (p.hc * p.hidden);
    device const float* inj = inject + ulong(tok) * p.hc;
    for (uint s = 0; s < p.hc; ++s) {
        const float w = 2.0f * sigmoid_f32(inj[s]);
        device float4* dp = reinterpret_cast<device float4*>(dst + s * p.hidden);
        dp[d4] = fma(b, w, dp[d4]);
    }
}

// Fused HC post-combine + next block's grouped RMSNorm!
// Updates res_hc in-place AND writes normalized xn in ONE single pass (keeps res_hc
// in registers -> eliminates 78 dispatches + 78 full res_hc reads in decode & prefill!).
// Grid: (hc = 4, n_tok, 1), Threadgroup: (256, 1, 1).
kernel void hc_post_combine_norm(
    device float*       res_hc    [[buffer(0)]],  // [n_tok, hc, hidden] (in-place)
    device const float* block_out [[buffer(1)]],  // [n_tok, hidden]
    device const float* inject    [[buffer(2)]],  // [n_tok, hc]
    device const float* w_norm    [[buffer(3)]],  // [hc, hidden]
    device float*       xn        [[buffer(4)]],  // [n_tok, hc, hidden]
    constant HcParams&  p         [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]],
    uint  sgid                    [[simdgroup_index_in_threadgroup]]) {
    const uint s = tgid.x;
    const uint tok = tgid.y;
    if (s >= p.hc || tok >= p.n_tok) return;

    const float w_inj = 2.0f * sigmoid_f32(inject[ulong(tok) * p.hc + s]);
    const ulong base = (ulong(tok) * p.hc + s) * p.hidden;
    device float4* rv = reinterpret_cast<device float4*>(res_hc + base);
    device const float4* bv = reinterpret_cast<device const float4*>(block_out + ulong(tok) * p.hidden);
    device const float4* wv = reinterpret_cast<device const float4*>(w_norm + ulong(s) * p.hidden);
    device float4* ov = reinterpret_cast<device float4*>(xn + base);

    // hidden = 2048 -> n4 = 512 -> exactly 2 float4s per thread for 256 threads!
    const float4 r0 = fma(bv[tid],       w_inj, rv[tid]);
    const float4 r1 = fma(bv[tid + 256], w_inj, rv[tid + 256]);
    rv[tid]       = r0;
    rv[tid + 256] = r1;

    float sg_s = simd_sum(dot(r0, r0) + dot(r1, r1));
    threadgroup float shared_sum[8];
    if (lane == 0) shared_sum[sgid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3] +
                shared_sum[4] + shared_sum[5] + shared_sum[6] + shared_sum[7];
    const float inv_rms = rsqrt(tot / float(p.hidden) + p.eps);

    ov[tid]       = r0 * inv_rms * wv[tid];
    ov[tid + 256] = r1 * inv_rms * wv[tid + 256];
}
