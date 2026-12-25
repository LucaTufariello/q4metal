#include "common.metal"

struct QsaParams {
    uint n_tok;
    uint pos0;           // Starting sequence position of token 0 in this batch
    uint n_heads;        // 16
    uint n_kv_heads;     // 2
    uint head_dim;       // 256
    uint rope_dim;       // 64
    uint idx_heads;      // 4
    uint idx_dim;        // 128
    uint kpool;          // 4 (tokens per micro-block)
    uint max_sel_blocks; // 512 (2048 / 4)
    uint save_all_slots; // 1 during MTP verify (B <= 4)
    uint out_slots[4];   // ring slots for t = 0..3 when save_all_slots == 1
    uint slot_tail_stride_floats; // stride between slots in idx_tail buffer (in floats)
    float rope_freq_base;// 1e7f
    float eps;           // 1e-6f
};

// NeoX half-split partial RoPE on first `rope_dim` (64) elements of a head vector.
// Pairs (i, i + rope_dim/2) for i in 0..31.
inline void apply_partial_rope_inplace(thread float* vec_lo, thread float* vec_hi,
                                       uint pair_idx, uint rope_dim, uint pos, float freq_base) {
    float freq = pow(freq_base, -float(2 * pair_idx) / float(rope_dim));
    float theta = float(pos) * freq;
    float cs = cos(theta);
    float sn = sin(theta);
    float x0 = *vec_lo;
    float x1 = *vec_hi;
    *vec_lo = x0 * cs - x1 * sn;
    *vec_hi = x0 * sn + x1 * cs;
}

// Quantizes 32 floats into one block_q8_0 (called by 1 SIMDgroup of 32 lanes!).
inline void store_q8_0_block_simd(float val, device block_q8_0* dst_blk, uint lane) {
    float amax = simd_max(fabs(val));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0) dst_blk->d = half(d);
    int q = int(rint(val * id));
    dst_blk->qs[lane] = int8_t(clamp(q, -127, 127));
}

// ============================================================================
// 1. Q+Gate split, per-head Q RMSNorm, partial RoPE (dim=64)
// Grid: (n_heads = 16, n_tok, 1), Threadgroup: (32, 1, 1) -> 1 SIMDgroup per head (8 floats/lane).
// ============================================================================
kernel void qsa_q_norm_rope_split(
    device const float* q_full   [[buffer(0)]],  // [n_tok, 16 * 512] interleaved [Q(256) | gate(256)]
    device const float* q_norm_w [[buffer(1)]],  // [256]
    device float*       q_out    [[buffer(2)]],  // [n_tok, 16, 256]
    device float*       gate_out [[buffer(3)]],  // [n_tok, 16, 256]
    constant QsaParams& p        [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint h = tgid.x;
    const uint tok = tgid.y;
    if (h >= p.n_heads || tok >= p.n_tok) return;

    const ulong src_base = ulong(tok) * (p.n_heads * p.head_dim * 2) + ulong(h) * (p.head_dim * 2);
    const ulong dst_base = (ulong(tok) * p.n_heads + h) * p.head_dim;

    // Copy gate slice (256 floats = 8 per lane) and accumulate Q sum-of-squares
    float qv[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = k * 32 + lane;
        float val = q_full[src_base + d];
        qv[k] = val;
        sum_sq += val * val;
        gate_out[dst_base + d] = q_full[src_base + p.head_dim + d];
    }

    float tot_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(tot_sq / float(p.head_dim) + p.eps);

    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = k * 32 + lane;
        qv[k] = qv[k] * inv_rms * q_norm_w[d];
    }

    // Partial NeoX RoPE on first 64 dims: k=0 holds dims [0..31], k=1 holds dims [32..63]!
    apply_partial_rope_inplace(&qv[0], &qv[1], lane, p.rope_dim, p.pos0 + tok, p.rope_freq_base);

    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        q_out[dst_base + k * 32 + lane] = qv[k];
    }
}

// ============================================================================
// 2. K RMSNorm + partial RoPE + Q8_0 KV Cache Append (K and V)
// Grid: (n_kv_heads = 2, n_tok, 1), Threadgroup: (32, 1, 1).
// ============================================================================
kernel void qsa_kv_norm_rope_store_q8_0(
    device const float* k_in      [[buffer(0)]],  // [n_tok, 2, 256]
    device const float* v_in      [[buffer(1)]],  // [n_tok, 2, 256]
    device const float* k_norm_w  [[buffer(2)]],  // [256]
    device block_q8_0*  k_cache   [[buffer(3)]],  // [max_ctx, 2 * 8 blocks]
    device block_q8_0*  v_cache   [[buffer(4)]],  // [max_ctx, 2 * 8 blocks]
    constant QsaParams& p         [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
    const uint h = tgid.x;
    const uint tok = tgid.y;
    if (h >= p.n_kv_heads || tok >= p.n_tok) return;

    const ulong src_base = (ulong(tok) * p.n_kv_heads + h) * p.head_dim;
    const uint pos = p.pos0 + tok;
    const uint blocks_per_head = p.head_dim / QK8_0;  // 8
    const ulong cache_blk_base = (ulong(pos) * p.n_kv_heads + h) * blocks_per_head;

    float kv[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = k * 32 + lane;
        float val = k_in[src_base + d];
        kv[k] = val;
        sum_sq += val * val;
    }

    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.head_dim) + p.eps);
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        kv[k] = kv[k] * inv_rms * k_norm_w[k * 32 + lane];
    }

    apply_partial_rope_inplace(&kv[0], &kv[1], lane, p.rope_dim, pos, p.rope_freq_base);

    // Store K and V quantized to Q8_0 (each k in 0..7 is 1 exact 32-element Q8_0 block!)
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        store_q8_0_block_simd(kv[k], k_cache + cache_blk_base + k, lane);
        float vv = v_in[src_base + k * 32 + lane];
        store_q8_0_block_simd(vv, v_cache + cache_blk_base + k, lane);
    }
}

// ============================================================================
// 3. Indexer Q norm + partial RoPE (4 heads x 128)
// Grid: (idx_heads = 4, n_tok, 1), Threadgroup: (32, 1, 1) -> 4 floats/lane.
// ============================================================================
kernel void qsa_indexer_q_norm_rope(
    device float*       idx_q    [[buffer(0)]],  // [n_tok, 4, 128] (in-place)
    device const float* q_norm_w [[buffer(1)]],  // [128]
    constant QsaParams& p        [[buffer(2)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]) {
    const uint h = tgid.x;
    const uint tok = tgid.y;
    if (h >= p.idx_heads || tok >= p.n_tok) return;

    const ulong base = (ulong(tok) * p.idx_heads + h) * p.idx_dim;
    float qv[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        float v = idx_q[base + k * 32 + lane];
        qv[k] = v;
        sum_sq += v * v;
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.idx_dim) + p.eps);
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        qv[k] = qv[k] * inv_rms * q_norm_w[k * 32 + lane];
    }
    apply_partial_rope_inplace(&qv[0], &qv[1], lane, p.rope_dim, p.pos0 + tok, p.rope_freq_base);
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        idx_q[base + k * 32 + lane] = qv[k];
    }
}

// ============================================================================
// 4. Indexer 4-token micro-block K pooling, norm, RoPE (at block's first token!)
//    Updates idx_tail[128] and writes completed FP16 pooled blocks into idx_k_blocks.
// Grid: (1, 1, 1), Threadgroup: (32, 1, 1) -> 4 floats/lane (128 dims total!).
// ============================================================================
kernel void qsa_indexer_k_pool_update(
    device const float* idx_k_raw    [[buffer(0)]],  // [n_tok, 128]
    device const float* k_norm_w     [[buffer(1)]],  // [128]
    device const float* idx_tail_in  [[buffer(2)]],  // [128] (active slot)
    device float*       idx_tail_all [[buffer(3)]],  // base of this layer's tail slots
    device half*        idx_k_blocks [[buffer(4)]],  // [max_blocks, 128]
    constant QsaParams& p            [[buffer(5)]],
    uint lane                        [[thread_index_in_simdgroup]]) {
    float acc[4];
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        acc[k] = idx_tail_in[k * 32 + lane];
    }

    for (uint t = 0; t < p.n_tok; ++t) {
        const uint pos = p.pos0 + t;
        const uint rem = pos % p.kpool;
        if (rem == 0) {
            acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
        }
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            acc[k] += idx_k_raw[ulong(t) * p.idx_dim + k * 32 + lane];
        }

        if (rem == p.kpool - 1) {
            // Micro-block completed! Mean -> RMSNorm -> partial RoPE at first member (pos - 3)
            const float inv_k = 1.0f / float(p.kpool);
            float mean_v[4];
            float sum_sq = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                mean_v[k] = acc[k] * inv_k;
                sum_sq += mean_v[k] * mean_v[k];
            }
            float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.idx_dim) + p.eps);
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                mean_v[k] = mean_v[k] * inv_rms * k_norm_w[k * 32 + lane];
            }
            const uint block_idx = pos / p.kpool;
            const uint block_first_pos = block_idx * p.kpool;
            apply_partial_rope_inplace(&mean_v[0], &mean_v[1], lane, p.rope_dim, block_first_pos, p.rope_freq_base);
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                idx_k_blocks[ulong(block_idx) * p.idx_dim + k * 32 + lane] = half(mean_v[k]);
            }
            acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
        }

        if (p.save_all_slots && t < 4) {
            device float* dst = idx_tail_all + ulong(p.out_slots[t]) * p.slot_tail_stride_floats;
            #pragma unroll
            for (uint k = 0; k < 4; ++k) dst[k * 32 + lane] = acc[k];
        }
    }

    if (!p.save_all_slots) {
        device float* dst = idx_tail_all + ulong(p.out_slots[0]) * p.slot_tail_stride_floats;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) dst[k * 32 + lane] = acc[k];
    }
}

// ============================================================================
// 5. Indexer Block Scoring: score[tok, b] = (1/sqrt(128)) * sum_h ReLU(q_h . k_pool[b])
// Grid: (ceil(n_blocks / 4), n_tok, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void qsa_indexer_score_blocks(
    device const float* idx_q        [[buffer(0)]],  // [n_tok, 4, 128]
    device const half*  idx_k_blocks [[buffer(1)]],  // [n_blocks, 128]
    device float*       scores       [[buffer(2)]],  // [n_tok, n_blocks]
    constant QsaParams& p            [[buffer(3)]],
    constant uint&      n_blocks     [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint b = tgid.x * 4 + sgid;
    const uint tok = tgid.y;
    if (b >= n_blocks || tok >= p.n_tok) return;

    const uint pos = p.pos0 + tok;
    const uint block_last_pos = (b + 1) * p.kpool - 1;
    if (block_last_pos > pos) {
        if (lane == 0) scores[ulong(tok) * n_blocks + b] = -INFINITY;
        return;
    }

    const half4 k4 = reinterpret_cast<device const half4*>(idx_k_blocks + ulong(b) * p.idx_dim)[lane];
    const float4 kv = float4(k4);

    float total = 0.0f;
    for (uint h = 0; h < p.idx_heads; ++h) {
        const float4 qv = reinterpret_cast<device const float4*>(
            idx_q + (ulong(tok) * p.idx_heads + h) * p.idx_dim)[lane];
        float d = simd_sum(dot(qv, kv));
        total += max(0.0f, d);
    }
    if (lane == 0) {
        scores[ulong(tok) * n_blocks + b] = total * rsqrt(float(p.idx_dim));
    }
}

// Order-preserving IEEE-754 float -> uint32 mapping for exact radix selection.
inline uint qsa_float_to_ord(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ============================================================================
// 6. Top-512 Block Selection per token (outputs block indices + active count)
// Grid: (n_tok, 1, 1), Threadgroup: (256, 1, 1).
// When visible blocks <= 512 (seq_len <= 2048), skips sorting and selects all!
// For > 512 blocks, uses exact 8-bit MSB radix select (<= 4 passes instead of 22!).
// ============================================================================
kernel void qsa_select_top512_blocks(
    device const float* scores       [[buffer(0)]],  // [n_tok, n_blocks]
    device int32_t*     sel_blocks   [[buffer(1)]],  // [n_tok, 512]
    device uint32_t*    sel_counts   [[buffer(2)]],  // [n_tok]
    constant QsaParams& p            [[buffer(3)]],
    constant uint&      n_blocks     [[buffer(4)]],
    uint tok                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]) {
    if (tok >= p.n_tok) return;

    const uint pos = p.pos0 + tok;
    const uint vis_blocks = (pos + 1) / p.kpool;  // completed blocks whose last pos <= pos
    device int32_t* dst = sel_blocks + ulong(tok) * p.max_sel_blocks;

    if (vis_blocks <= p.max_sel_blocks) {
        for (uint b = tid; b < vis_blocks; b += 256) {
            dst[b] = int32_t(b);
        }
        if (tid == 0) sel_counts[tok] = vis_blocks;
        return;
    }

    // Exact 8-bit MSB radix select over order-preserving uint32 scores (at most 4 global passes!)
    device const float* sc = scores + ulong(tok) * n_blocks;
    threadgroup atomic_uint tg_hist[256];
    threadgroup atomic_uint tg_cnt;
    threadgroup uint tg_prefix;
    threadgroup uint tg_done;

    uint prefix = 0u;
    uint match_mask = 0u;
    uint above_cnt = 0u;

    for (uint pass = 0; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = tid; b < vis_blocks; b += 256) {
            uint ord = qsa_float_to_ord(sc[b]);
            if ((ord & match_mask) == prefix) {
                uint bin = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            uint running = above_cnt;
            uint chosen = 0u;
            uint chosen_cnt = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&tg_hist[bin], memory_order_relaxed);
                if (running + c >= p.max_sel_blocks) {
                    chosen = uint(bin);
                    chosen_cnt = c;
                    break;
                }
                running += c;
            }
            above_cnt = running;
            prefix |= (chosen << shift);
            tg_prefix = prefix;
            // Stop early as soon as the cutoff bin has an exact boundary or single element!
            tg_done = ((running + chosen_cnt == p.max_sel_blocks) || (chosen_cnt <= 1u)) ? 1u : 0u;
            atomic_store_explicit(&tg_cnt, above_cnt, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix = tg_prefix;
        match_mask |= (0xFFu << shift);
        above_cnt = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
        if (tg_done != 0u) break;
    }

    // Gather blocks strictly > cutoff prefix first, then fill ties == cutoff prefix up to max_sel_blocks
    // (When tg_done stopped early, prefix holds the exact chosen upper-bit prefix; match_mask masks active bits!)
    const uint cutoff_pfx = prefix;
    const uint active_mask = match_mask;
    if (tid == 0) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < vis_blocks; b += 256) {
        uint ord_m = qsa_float_to_ord(sc[b]) & active_mask;
        if (ord_m > cutoff_pfx) {
            uint idx = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
            if (idx < p.max_sel_blocks) dst[idx] = int32_t(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < vis_blocks; b += 256) {
        uint ord_m = qsa_float_to_ord(sc[b]) & active_mask;
        if (ord_m == cutoff_pfx) {
            uint idx = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
            if (idx < p.max_sel_blocks) dst[idx] = int32_t(b);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        sel_counts[tok] = min(p.max_sel_blocks, atomic_load_explicit(&tg_cnt, memory_order_relaxed));
    }
}

// ============================================================================
// 7. Fused Sparse Q8_0 FlashAttention + Sigmoid Output Gate!
//    Attends ONLY to the selected <= 512 micro-blocks (<= 2048 tokens) + trailing tail (0..3 tokens).
// Grid: (n_heads = 16, n_tok, 1), Threadgroup: (32, 1, 1) -> 1 SIMDgroup per Q head (8 floats/lane).
// ============================================================================
inline void attend_qsa_token(
    uint kv_pos,
    uint kvh,
    uint n_kv_heads,
    uint blocks_per_head,
    uint lane,
    float kq_scale,
    device const block_q8_0* k_cache,
    device const block_q8_0* v_cache,
    thread const float qv[8],
    thread float acc[8],
    thread float& m_max,
    thread float& l_sum) {
    const ulong blk_base = (ulong(kv_pos) * n_kv_heads + kvh) * blocks_per_head;
    float dot_qk = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        device const block_q8_0* kb = k_cache + blk_base + k;
        float kd = float(kb->d) * float(kb->qs[lane]);
        dot_qk = fma(qv[k], kd, dot_qk);
    }
    float score = simd_sum(dot_qk) * kq_scale;

    float m_new = max(m_max, score);
    float exp_old = exp(m_max - m_new);
    float exp_cur = exp(score - m_new);
    l_sum = l_sum * exp_old + exp_cur;

    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        device const block_q8_0* vb = v_cache + blk_base + k;
        float vd = float(vb->d) * float(vb->qs[lane]);
        acc[k] = fma(acc[k], exp_old, exp_cur * vd);
    }
    m_max = m_new;
}

kernel void qsa_sparse_flash_attn_q8_0(
    device const float*      q_in       [[buffer(0)]],  // [n_tok, 16, 256]
    device const float*      gate_in    [[buffer(1)]],  // [n_tok, 16, 256]
    device const block_q8_0* k_cache    [[buffer(2)]],  // [max_ctx, 2 * 8 blocks]
    device const block_q8_0* v_cache    [[buffer(3)]],  // [max_ctx, 2 * 8 blocks]
    device const int32_t*    sel_blocks [[buffer(4)]],  // [n_tok, 512]
    device const uint32_t*   sel_counts [[buffer(5)]],  // [n_tok]
    device float*            out        [[buffer(6)]],  // [n_tok, 16, 256]
    constant QsaParams&      p          [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
    const uint qh = tgid.x;
    const uint tok = tgid.y;
    if (qh >= p.n_heads || tok >= p.n_tok) return;

    const uint kvh = qh / (p.n_heads / p.n_kv_heads);  // 8 Q heads per KV head
    const uint pos = p.pos0 + tok;
    const uint blocks_per_head = p.head_dim / QK8_0;   // 8
    const float kq_scale = rsqrt(float(p.head_dim));

    const ulong q_base = (ulong(tok) * p.n_heads + qh) * p.head_dim;
    float qv[8];
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        qv[k] = q_in[q_base + k * 32 + lane];
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    // 1. Attend to selected completed 4-token micro-blocks
    //    When vis_blocks <= max_sel_blocks (pos < 2048), ALL completed blocks 0..vis_blocks-1
    //    are selected without needing sel_blocks/sel_counts!
    const uint vis_blocks = (pos + 1) / p.kpool;
    const bool all_vis = (vis_blocks <= p.max_sel_blocks);
    const uint n_sel = all_vis ? vis_blocks : sel_counts[tok];
    device const int32_t* sb = sel_blocks + ulong(tok) * p.max_sel_blocks;
    for (uint bi = 0; bi < n_sel; ++bi) {
        const uint blk_id = all_vis ? bi : uint(sb[bi]);
        const uint base_pos = blk_id * p.kpool;
        for (uint m = 0; m < p.kpool; ++m) {
            attend_qsa_token(base_pos + m, kvh, p.n_kv_heads, blocks_per_head,
                             lane, kq_scale, k_cache, v_cache, qv, acc, m_max, l_sum);
        }
    }

    // 2. Always attend to the trailing incomplete tail tokens (0..3 tokens)
    const uint tail_start = vis_blocks * p.kpool;
    for (uint kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
        attend_qsa_token(kv_pos, kvh, p.n_kv_heads, blocks_per_head,
                         lane, kq_scale, k_cache, v_cache, qv, acc, m_max, l_sum);
    }

    // 3. Normalize by l_sum and fuse sigmoid(gate)
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = k * 32 + lane;
        const float g = sigmoid_f32(gate_in[q_base + d]);
        out[q_base + d] = (acc[k] * inv_l) * g;
    }
}

// ============================================================================
// 7a-prefill. GQA-8 Shared-KV Sparse Q8_0 FlashAttention for Prefill!
//     8 SIMDgroups (256 threads) = ALL 8 Q heads sharing ONE KV head!
//     Cooperatively dequantizes a 4-token micro-block of K & V ONCE into
//     8 KB threadgroup SRAM (8x LESS DRAM BANDWIDTH -> cuts +570 ms/chunk at
//     pos0 >= 2048 down to ~70 ms/chunk!!).
// Grid: (n_kv_heads = 2, n_tok, 1), Threadgroup: (32, 8, 1).
// ============================================================================
inline void load_qsa_microblock_kv_sram(
    uint base_pos,
    uint n_valid,
    uint kvh,
    uint n_kv_heads,
    uint sgid,
    uint lane,
    device const block_q8_0* k_cache,
    device const block_q8_0* v_cache,
    threadgroup float* sK,
    threadgroup float* sV) {
    // 8 SGs = 4 tokens (m = sgid >> 1) x 2 halves of 256 dims (b0 = (sgid & 1) * 4 blocks)!
    const uint m = sgid >> 1;
    const uint b0 = (sgid & 1) * 4;
    if (m < n_valid) {
        const ulong blk_base = (ulong(base_pos + m) * n_kv_heads + kvh) * 8u;
        const uint s_base = m * 256u + b0 * 32u + lane;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            device const block_q8_0* kb = k_cache + blk_base + b0 + k;
            device const block_q8_0* vb = v_cache + blk_base + b0 + k;
            sK[s_base + k * 32u] = float(kb->d) * float(kb->qs[lane]);
            sV[s_base + k * 32u] = float(vb->d) * float(vb->qs[lane]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void attend_qsa_sram_block(
    uint n_valid,
    uint lane,
    float kq_scale,
    threadgroup const float* sK,
    threadgroup const float* sV,
    thread const float qv[8],
    thread float acc[8],
    thread float& m_max,
    thread float& l_sum) {
    for (uint m = 0; m < n_valid; ++m) {
        const uint sb = m * 256u + lane;
        float dot_qk = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            dot_qk = fma(qv[k], sK[sb + k * 32u], dot_qk);
        }
        float score = simd_sum(dot_qk) * kq_scale;
        float m_new = max(m_max, score);
        float exp_old = exp(m_max - m_new);
        float exp_cur = exp(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            acc[k] = fma(acc[k], exp_old, exp_cur * sV[sb + k * 32u]);
        }
        m_max = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// 7a-prefill. Hardware simdgroup_matrix GQA-8 Sparse Q8_0 FlashAttention!
//     - Processes 8 GQA Q heads x 32 KV tokens (8 micro-blocks) per iteration!
//     - ALL 8 O_acc[0..7] stay in hardware MMA registers across the ENTIRE loop,
//       rescaled via 1-cycle simdgroup_multiply(O_acc, mDiag, O_acc)!
//     - Loads 64 dims (2 Q8_0 blocks) per barrier -> 5.56x faster than 1-head/TG
//       at pos0 >= 2048 (102.6 ms vs 570 ms, 9.9 KB TG SRAM -> 3 TGs/core!)
// Grid: (n_kv_heads = 2, n_tok, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void qsa_sparse_flash_attn_gqa8_q8_0(
    device const float*      q_in       [[buffer(0)]],  // [n_tok, 16, 256]
    device const float*      gate_in    [[buffer(1)]],  // [n_tok, 16, 256]
    device const block_q8_0* k_cache    [[buffer(2)]],  // [max_ctx, 2 * 8 blocks]
    device const block_q8_0* v_cache    [[buffer(3)]],  // [max_ctx, 2 * 8 blocks]
    device const int32_t*    sel_blocks [[buffer(4)]],  // [n_tok, 512]
    device const uint32_t*   sel_counts [[buffer(5)]],  // [n_tok]
    device float*            out        [[buffer(6)]],  // [n_tok, 16, 256]
    constant QsaParams&      p          [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint kvh = tgid.x;
    const uint tok = tgid.y;
    if (kvh >= p.n_kv_heads || tok >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint pos = p.pos0 + tok;
    const float kq_scale = rsqrt(float(p.head_dim));
    const uint qh0 = kvh * 8u;

    threadgroup half  sQ[8 * 264];    // 4,224 B
    threadgroup half  sKV[32 * 72];   // 4,608 B
    threadgroup half  sP[8 * 36];     //   576 B
    threadgroup float sDiag[64];      //   256 B
    threadgroup float sMax[8];
    threadgroup float sSum[8];
    threadgroup uint  sPos[32];

    const ulong q_tok_base = (ulong(tok) * p.n_heads + qh0) * 256u;
    for (uint i = tid; i < 512; i += 128) {
        const uint h  = i >> 6;
        const uint d4 = i & 63;
        float4 qv = reinterpret_cast<device const float4*>(q_in + q_tok_base + h * 256u)[d4];
        *reinterpret_cast<threadgroup half4*>(sQ + h * 264u + d4 * 4u) = half4(qv);
    }
    if (tid < 64) sDiag[tid] = 0.0f;
    if (tid < 8)  { sMax[tid] = -INFINITY; sSum[tid] = 0.0f; }

    simdgroup_float8x8 o_acc[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint vis_blocks = (pos + 1) / p.kpool;
    const bool all_vis = (vis_blocks <= p.max_sel_blocks);
    const uint n_sel = all_vis ? vis_blocks : sel_counts[tok];
    const uint tail_start = vis_blocks * p.kpool;
    const uint n_tail = (pos + 1) - tail_start;
    const uint total_kv = n_sel * p.kpool + n_tail;
    device const int32_t* sb = sel_blocks + ulong(tok) * p.max_sel_blocks;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kt  = tid >> 2;
    const uint sub = (tid & 3) * 8;

    for (uint kv0 = 0; kv0 < total_kv; kv0 += 32u) {
        const uint n_valid = min(32u, total_kv - kv0);

        if (tid < 32) {
            uint gi = kv0 + tid;
            if (gi < n_sel * p.kpool) {
                uint bi = gi >> 2;
                uint m  = gi & 3;
                uint blk_id = all_vis ? bi : uint(sb[bi]);
                sPos[tid] = blk_id * p.kpool + m;
            } else if (gi < total_kv) {
                sPos[tid] = tail_start + (gi - n_sel * p.kpool);
            } else {
                sPos[tid] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint my_kv_pos = sPos[kt];
        const bool valid_kt = (kt < n_valid);
        const ulong my_blk_base = (ulong(my_kv_pos) * p.n_kv_heads + kvh) * 8u;

        // 1. S[8, 32] = Q[8, 256] @ K^T[256, 32]
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d_blk = 0; d_blk < 8; d_blk += 2) {
            threadgroup half4* dstK0 = reinterpret_cast<threadgroup half4*>(sKV + kt * 72u + sub);
            threadgroup half4* dstK1 = reinterpret_cast<threadgroup half4*>(sKV + kt * 72u + 32u + sub);
            if (valid_kt) {
                device const block_q8_0* kb0 = k_cache + my_blk_base + d_blk;
                const half kd0 = kb0->d;
                device const ushort* s0 = reinterpret_cast<device const ushort*>(kb0->qs + sub);
                ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
                dstK0[0] = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8)) * kd0;
                dstK0[1] = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8)) * kd0;

                device const block_q8_0* kb1 = kb0 + 1;
                const half kd1 = kb1->d;
                device const ushort* s1 = reinterpret_cast<device const ushort*>(kb1->qs + sub);
                ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
                dstK1[0] = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8)) * kd1;
                dstK1[1] = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8)) * kd1;
            } else {
                dstK0[0] = half4(0.0h); dstK0[1] = half4(0.0h);
                dstK1[0] = half4(0.0h); dstK1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint q_d0 = d_blk * 32u;
            #pragma unroll
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mQ, mK;
                simdgroup_load(mQ, sQ + q_d0 + kk, 264);
                simdgroup_load(mK, sKV + (sgid * 8) * 72u + kk, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, mQ, mK, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sScores = reinterpret_cast<threadgroup float*>(sKV);
        simdgroup_store(s_acc, sScores + sgid * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online Softmax + diagonal exp_old
        #pragma unroll
        for (uint hh = 0; hh < 2; ++hh) {
            const uint h = sgid * 2 + hh;
            const float sc = (lane < n_valid) ? (sScores[h * 32u + lane] * kq_scale) : -INFINITY;
            const float m_old = sMax[h];
            const float m_blk = simd_max(sc);
            const float m_new = max(m_old, m_blk);
            const float exp_old = (m_old > -1e30f) ? exp(m_old - m_new) : 0.0f;
            const float pv = (lane < n_valid) ? exp(sc - m_new) : 0.0f;
            const float l_blk = simd_sum(pv);
            sP[h * 36u + lane] = half(pv);
            if (lane == 0) {
                sMax[h] = m_new;
                sSum[h] = sSum[h] * exp_old + l_blk;
                sDiag[h * 8u + h] = exp_old;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kv0 > 0) {
            simdgroup_float8x8 mDiag;
            simdgroup_load(mDiag, sDiag, 8);
            #pragma unroll
            for (uint j = 0; j < 8; ++j) simdgroup_multiply(o_acc[j], mDiag, o_acc[j]);
        }

        // 3. O_acc += P[8, 32] @ V[32, 256]
        #pragma unroll
        for (uint st = 0; st < 4; ++st) {
            const uint d_blk = st * 2;
            threadgroup half4* dstV0 = reinterpret_cast<threadgroup half4*>(sKV + kt * 72u + sub);
            threadgroup half4* dstV1 = reinterpret_cast<threadgroup half4*>(sKV + kt * 72u + 32u + sub);
            if (valid_kt) {
                device const block_q8_0* vb0 = v_cache + my_blk_base + d_blk;
                const half vd0 = vb0->d;
                device const ushort* s0 = reinterpret_cast<device const ushort*>(vb0->qs + sub);
                ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
                dstV0[0] = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8)) * vd0;
                dstV0[1] = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8)) * vd0;

                device const block_q8_0* vb1 = vb0 + 1;
                const half vd1 = vb1->d;
                device const ushort* s1 = reinterpret_cast<device const ushort*>(vb1->qs + sub);
                ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
                dstV1[0] = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8)) * vd1;
                dstV1[1] = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8)) * vd1;
            } else {
                dstV0[0] = half4(0.0h); dstV0[1] = half4(0.0h);
                dstV1[0] = half4(0.0h); dstV1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mP, mV0, mV1;
                simdgroup_load(mP,  sP  + kk, 36);
                simdgroup_load(mV0, sKV + kk * 72u + sgid * 16 + 0, 72);
                simdgroup_load(mV1, sKV + kk * 72u + sgid * 16 + 8, 72);
                simdgroup_multiply_accumulate(o_acc[st * 2 + 0], mP, mV0, o_acc[st * 2 + 0]);
                simdgroup_multiply_accumulate(o_acc[st * 2 + 1], mP, mV1, o_acc[st * 2 + 1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by sSum[h] and fuse sigmoid(gate)
    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sKV) + sgid * 64;
    #pragma unroll
    for (uint st = 0; st < 4; ++st) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(o_acc[st * 2 + c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                const uint h  = idx >> 3;
                const uint dc = st * 64u + sgid * 16u + c * 8u + (idx & 7);
                const float inv_l = (sSum[h] > 0.0f) ? (1.0f / sSum[h]) : 0.0f;
                const float g = sigmoid_f32(gate_in[q_tok_base + h * 256u + dc]);
                out[q_tok_base + h * 256u + dc] = (sOut[idx] * inv_l) * g;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 7b. GQA-8 Split-K Sparse Q8_0 FlashAttention for Decode (n_tok <= 4, seq >= 128)
//     8x less KV DRAM bandwidth (shares K/V across 8 GQA Q heads in SRAM) AND
//     16-way K parallelism across all 16 M1 Pro GPU cores!
// Grid: (n_kv_heads = 2, split_k, n_tok), Threadgroup: (32, 8, 1).
// ============================================================================
kernel void qsa_sparse_flash_attn_splitk_q8_0(
    device const float*      q_in       [[buffer(0)]],  // [n_tok, 16, 256]
    device const block_q8_0* k_cache    [[buffer(1)]],  // [max_ctx, 2 * 8 blocks]
    device const block_q8_0* v_cache    [[buffer(2)]],  // [max_ctx, 2 * 8 blocks]
    device const int32_t*    sel_blocks [[buffer(3)]],  // [n_tok, 512]
    device const uint32_t*   sel_counts [[buffer(4)]],  // [n_tok]
    device float*            split_out  [[buffer(5)]],  // [n_tok, 16, split_k, 256]
    device float*            split_ml   [[buffer(6)]],  // [n_tok, 16, split_k, 2]
    constant QsaParams&      p          [[buffer(7)]],
    constant uint&           split_k    [[buffer(8)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint kvh = tgid.x;
    const uint sp  = tgid.y;
    const uint tok = tgid.z;
    if (kvh >= p.n_kv_heads || sp >= split_k || tok >= p.n_tok) return;

    const uint qh = kvh * 8u + sgid;
    const uint pos = p.pos0 + tok;
    const float kq_scale = rsqrt(float(p.head_dim));

    threadgroup float sK[4 * 256];
    threadgroup float sV[4 * 256];

    const ulong q_base = (ulong(tok) * p.n_heads + qh) * p.head_dim;
    float qv[8];
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        qv[k] = q_in[q_base + k * 32 + lane];
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const uint vis_blocks = (pos + 1) / p.kpool;
    const bool all_vis = (vis_blocks <= p.max_sel_blocks);
    const uint n_sel = all_vis ? vis_blocks : sel_counts[tok];
    const uint bi_start = (n_sel * sp) / split_k;
    const uint bi_end   = (n_sel * (sp + 1)) / split_k;
    device const int32_t* sb = sel_blocks + ulong(tok) * p.max_sel_blocks;
    for (uint bi = bi_start; bi < bi_end; ++bi) {
        const uint blk_id = all_vis ? bi : uint(sb[bi]);
        load_qsa_microblock_kv_sram(blk_id * p.kpool, 4u, kvh, p.n_kv_heads, sgid, lane, k_cache, v_cache, sK, sV);
        attend_qsa_sram_block(4u, lane, kq_scale, sK, sV, qv, acc, m_max, l_sum);
    }

    // Split 0 also attends to the 0..3 trailing incomplete tail tokens
    if (sp == 0) {
        const uint tail_start = vis_blocks * p.kpool;
        const uint n_tail = (pos + 1) - tail_start;
        if (n_tail > 0) {
            load_qsa_microblock_kv_sram(tail_start, n_tail, kvh, p.n_kv_heads, sgid, lane, k_cache, v_cache, sK, sV);
            attend_qsa_sram_block(n_tail, lane, kq_scale, sK, sV, qv, acc, m_max, l_sum);
        }
    }

    const ulong sp_slot = (ulong(tok) * p.n_heads + qh) * split_k + sp;
    device float* dst_o = split_out + sp_slot * p.head_dim;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        dst_o[k * 32 + lane] = acc[k];
    }
    if (lane == 0) {
        split_ml[sp_slot * 2 + 0] = m_max;
        split_ml[sp_slot * 2 + 1] = l_sum;
    }
}

// ============================================================================
// 7c. Split-K Exact Online Log-Sum-Exp Merge + Sigmoid Output Gate
// Grid: (n_heads = 16, n_tok, 1), Threadgroup: (32, 1, 1).
// ============================================================================
kernel void qsa_sparse_flash_attn_merge(
    device const float* split_out [[buffer(0)]],  // [n_tok, 16, split_k, 256]
    device const float* split_ml  [[buffer(1)]],  // [n_tok, 16, split_k, 2]
    device const float* gate_in   [[buffer(2)]],  // [n_tok, 16, 256]
    device float*       out       [[buffer(3)]],  // [n_tok, 16, 256]
    constant QsaParams& p         [[buffer(4)]],
    constant uint&      split_k   [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  lane                    [[thread_index_in_simdgroup]]) {
    const uint qh = tgid.x;
    const uint tok = tgid.y;
    if (qh >= p.n_heads || tok >= p.n_tok) return;

    const ulong head_slot = ulong(tok) * p.n_heads + qh;
    const ulong sp_base = head_slot * split_k;
    device const float* ml = split_ml + sp_base * 2;

    float m_global = -INFINITY;
    for (uint sp = 0; sp < split_k; ++sp) {
        m_global = max(m_global, ml[sp * 2 + 0]);
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float l_tot = 0.0f;
    for (uint sp = 0; sp < split_k; ++sp) {
        const float m_sp = ml[sp * 2 + 0];
        const float l_sp = ml[sp * 2 + 1];
        if (l_sp > 0.0f) {
            const float w = exp(m_sp - m_global);
            l_tot += l_sp * w;
            device const float* po = split_out + (sp_base + sp) * p.head_dim;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                acc[k] = fma(po[k * 32 + lane], w, acc[k]);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const ulong q_base = head_slot * p.head_dim;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint d = k * 32 + lane;
        const float g = sigmoid_f32(gate_in[q_base + d]);
        out[q_base + d] = (acc[k] * inv_l) * g;
    }
}
