#include "common.metal"

struct MtpParams {
    uint n_tok;
    uint hidden;  // 2048
    uint hc;      // 4
    float eps;    // 1e-6f
};

// ============================================================================
// Fused NextN MTP input prep (matching qwen4exp graph_mtp exactly):
//   - h_norm: ONE single RMSNorm across ALL hc*hidden (8192) elements with nextn.hnorm[8192]
//   - e_norm: RMSNorm across hidden (2048) elements with nextn.enorm[2048]
//   - Output eh_in[n_tok * 4, 4096]: for each (tok, s in 0..3), concat [e_norm(2048) ; h_norm[s](2048)]
//     ready for a single gemv_q8_0(blk.40.nextn.eh_proj, eh_in) -> res_hc[n_tok, 4, 2048]!
// Grid: (n_tok, 1, 1), Threadgroup: (256, 1, 1) -> 8 SIMDgroups.
// ============================================================================
kernel void mtp_prepare_eh_input(
    device const float* tok_embd  [[buffer(0)]],  // [n_tok, 2048]
    device const float* h_trunk   [[buffer(1)]],  // [n_tok, 8192]
    device const float* w_enorm   [[buffer(2)]],  // [2048]
    device const float* w_hnorm   [[buffer(3)]],  // [8192]
    device float*       eh_in_out [[buffer(4)]],  // [n_tok * 4, 4096]
    constant MtpParams& p         [[buffer(5)]],
    uint tok                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]]) {
    if (tok >= p.n_tok) return;

    const uint hc_dim = p.hc * p.hidden;
    const uint n4_e = p.hidden / 4;
    const uint n4_h = hc_dim / 4;

    device const float4* ev = reinterpret_cast<device const float4*>(tok_embd + ulong(tok) * p.hidden);
    device const float4* hv = reinterpret_cast<device const float4*>(h_trunk + ulong(tok) * hc_dim);
    device const float4* we = reinterpret_cast<device const float4*>(w_enorm);
    device const float4* wh = reinterpret_cast<device const float4*>(w_hnorm);

    threadgroup float sg_e[8];
    threadgroup float sg_h[8];

    // 1. Compute full-width RMS for tok_embd (2048) and h_trunk (8192) simultaneously
    float sq_e = 0.0f;
    for (uint i = tid; i < n4_e; i += 256) {
        float4 v = ev[i];
        sq_e += dot(v, v);
    }
    float sq_h = 0.0f;
    for (uint i = tid; i < n4_h; i += 256) {
        float4 v = hv[i];
        sq_h += dot(v, v);
    }
    float se = simd_sum(sq_e);
    float sh = simd_sum(sq_h);
    if (lane == 0) { sg_e[sgid] = se; sg_h[sgid] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_e = sg_e[0]+sg_e[1]+sg_e[2]+sg_e[3]+sg_e[4]+sg_e[5]+sg_e[6]+sg_e[7];
    float tot_h = sg_h[0]+sg_h[1]+sg_h[2]+sg_h[3]+sg_h[4]+sg_h[5]+sg_h[6]+sg_h[7];
    float inv_rms_e = rsqrt(tot_e / float(p.hidden) + p.eps);
    float inv_rms_h = rsqrt(tot_h / float(hc_dim) + p.eps);

    // 2. Write eh_in[tok * 4 + s] = [e_norm(2048) ; h_norm_s(2048)]
    for (uint i = tid; i < n4_e; i += 256) {
        float4 en = ev[i] * inv_rms_e * we[i];
        for (uint s = 0; s < p.hc; ++s) {
            const uint h_idx = s * n4_e + i;
            float4 hn = hv[h_idx] * inv_rms_h * wh[h_idx];
            device float4* dst = reinterpret_cast<device float4*>(
                eh_in_out + (ulong(tok) * p.hc + s) * (2 * p.hidden));
            dst[i] = en;
            dst[n4_e + i] = hn;
        }
    }
}
