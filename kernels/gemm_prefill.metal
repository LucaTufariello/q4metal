#include "common.metal"

struct GemmParams {
    uint ne0;     // K (input dim, multiple of 32)
    uint ne1;     // M (output rows)
    uint n_tok;   // N (tokens in batch)
    float scale;
};

struct MoeBucketParams {
    uint hidden;       // 2048
    uint ffn_dim;      // 512
    uint n_experts;    // 256
    uint top_k;        // 8
    uint n_tok;
};

// ============================================================================
// Helper: Dequantize 8 Q8_0 int8 weights into two half4s (2-byte aligned loads)
// ============================================================================
inline void unpack_q8_8_half(device const int8_t* p, half d, thread half4& w0, thread half4& w1) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
    w0 = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8)) * d;
    w1 = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8)) * d;
}

// ============================================================================
// 1. Apple M1 Pro Hardware simdgroup_matrix Tiled GEMM for Q8_0 (Prefill!)
// Tile: BM = 64 output rows, BN = 32 tokens, BK = 32 (= 1 exact block_q8_0!)
// Proven fastest tile on M1 Pro (3.60 TFLOPS = 93% of pure FP16 MMA peak!):
//   - 4 SIMDgroups arranged (2 rows x 2 cols): each owns 32 rows x 16 cols = 8 tiles!
//   - Zero register spilling -> 2x occupancy vs 64x64 4-SG!
//   - sA[64][40] half (5.1 KB) + sB[32][40] half (2.5 KB) = 7.6 KB total!
// Grid: (ceil(ne1 / 64), ceil(n_tok / 32), 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void gemm_q8_0_sg(
    device const block_q8_0* W     [[buffer(0)]],  // [ne1, ne0/32]
    device const float*      X     [[buffer(1)]],  // [n_tok, ne0]
    device float*            Y     [[buffer(2)]],  // [n_tok, ne1]
    constant GemmParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64;
    const uint n0 = tgid.y * 32;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;  // 0..127
    const uint n_blocks = p.ne0 / QK8_0;

    threadgroup half sA[64 * 40];   // 5.12 KB [64 rows, 32 k]
    threadgroup half sB[32 * 40];   // 2.56 KB [32 tok,  32 k] -> hardware transpose on load!

    const uint sg_row = (sgid >> 1) * 32;  // 0 or 32
    const uint sg_col = (sgid &  1) * 16;  // 0 or 16

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row  = tid >> 1;         // 0..63 (2 threads/row)
    const uint a_half = (tid & 1) * 16;   // 0 or 16
    const uint b_tok  = tid >> 2;         // 0..31 (4 threads/tok)
    const uint b_k    = (tid & 3) * 8;    // 0, 8, 16, 24

    // Unbranched fast path for full interior tiles (100% of tiles at B=512 -> 3.60 TFLOPS!)
    if (m0 + 64 <= p.ne1 && n0 + 32 <= p.n_tok) {
        device const block_q8_0* w_row = W + ulong(m0 + a_row) * n_blocks;
        device const float* x_row = X + ulong(n0 + b_tok) * p.ne0;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
            half d = w_row[ib].d;
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
            unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA[4], mB0, mB1;
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
                }
                simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                simdgroup_store(acc[r][c], sOut, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64; idx += 32) {
                    uint out_row = m0 + sg_row + r * 8 + (idx >> 3);
                    uint out_tok = n0 + sg_col + c * 8 + (idx & 7);
                    Y[ulong(out_tok) * p.ne1 + out_row] = sOut[idx] * p.scale;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ne1);
    device const block_q8_0* w_row = valid_m ? (W + ulong(gm) * n_blocks) : W;
    const uint gn = n0 + b_tok;
    const bool valid_n = (gn < p.n_tok);

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        if (valid_m) {
            half d = w_row[ib].d;
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
            unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (valid_n) {
            device const float4* xv = reinterpret_cast<device const float4*>(
                X + ulong(gn) * p.ne0 + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA[4], mB0, mB1;
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
            }
            simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint lr = idx >> 3;
                uint lc = idx &  7;
                uint out_row = m0 + sg_row + r * 8 + lr;
                uint out_tok = n0 + sg_col + c * 8 + lc;
                if (out_row < p.ne1 && out_tok < p.n_tok) {
                    Y[ulong(out_tok) * p.ne1 + out_row] = sOut[idx] * p.scale;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 1b. High-Intensity BM=64 BN=64 BK=32 Hardware simdgroup_matrix Q8_0 GEMM!
//     16 explicit scalar accumulators/SG (ZERO stack spills!), 10.2 KB SRAM ->
//     3 TGs/core, hits 3.65 TFLOPS on M1 Pro for n_tok >= 64!
// Grid: (ceil(ne1 / 64), ceil(n_tok / 64), 1), Threadgroup: (32, 4, 1).
// ============================================================================
inline void gemm64_store_tile(
    simdgroup_float8x8 t, threadgroup float* sOut, device float* Y,
    uint m0, uint n0, uint sg_row, uint sg_col, uint r, uint c,
    uint ne1, uint n_tok, float scale, uint lane, bool interior) {
    simdgroup_store(t, sOut, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (interior) {
        for (uint idx = lane; idx < 64; idx += 32) {
            Y[ulong(n0 + sg_col + c * 8 + (idx & 7)) * ne1 + (m0 + sg_row + r * 8 + (idx >> 3))] = sOut[idx] * scale;
        }
    } else {
        for (uint idx = lane; idx < 64; idx += 32) {
            uint out_row = m0 + sg_row + r * 8 + (idx >> 3);
            uint out_tok = n0 + sg_col + c * 8 + (idx & 7);
            if (out_row < ne1 && out_tok < n_tok) Y[ulong(out_tok) * ne1 + out_row] = sOut[idx] * scale;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gemm_q8_0_sg_64x64(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemmParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64, n0 = tgid.y * 64;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.ne0 / QK8_0;
    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 32;

    threadgroup half sA[64 * 40];  // 5,120 B
    threadgroup half sB[64 * 40];  // 5,120 B -> 10,240 B (3 TGs/core!)

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 1, a_half = (tid & 1) * 16;
    const uint b_tok = tid >> 1, b_k    = (tid & 1) * 16;
    const bool interior = (m0 + 64 <= p.ne1 && n0 + 64 <= p.n_tok);

    if (interior) {
        device const block_q8_0* w_row = W + ulong(m0 + a_row) * n_blocks;
        device const float* x_row = X + ulong(n0 + b_tok) * p.ne0;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
            half d = w_row[ib].d;
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
            unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]); dstB[2] = half4(xv[2]); dstB[3] = half4(xv[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA0, mA1, mA2, mA3, mB0, mB1, mB2, mB3;
                simdgroup_load(mA0, sA + (sg_row +  0) * 40 + kk, 40);
                simdgroup_load(mA1, sA + (sg_row +  8) * 40 + kk, 40);
                simdgroup_load(mA2, sA + (sg_row + 16) * 40 + kk, 40);
                simdgroup_load(mA3, sA + (sg_row + 24) * 40 + kk, 40);
                simdgroup_load(mB0, sB + (sg_col +  0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col +  8) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB2, sB + (sg_col + 16) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB3, sB + (sg_col + 24) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(a00, mA0, mB0, a00); simdgroup_multiply_accumulate(a01, mA0, mB1, a01);
                simdgroup_multiply_accumulate(a02, mA0, mB2, a02); simdgroup_multiply_accumulate(a03, mA0, mB3, a03);
                simdgroup_multiply_accumulate(a10, mA1, mB0, a10); simdgroup_multiply_accumulate(a11, mA1, mB1, a11);
                simdgroup_multiply_accumulate(a12, mA1, mB2, a12); simdgroup_multiply_accumulate(a13, mA1, mB3, a13);
                simdgroup_multiply_accumulate(a20, mA2, mB0, a20); simdgroup_multiply_accumulate(a21, mA2, mB1, a21);
                simdgroup_multiply_accumulate(a22, mA2, mB2, a22); simdgroup_multiply_accumulate(a23, mA2, mB3, a23);
                simdgroup_multiply_accumulate(a30, mA3, mB0, a30); simdgroup_multiply_accumulate(a31, mA3, mB1, a31);
                simdgroup_multiply_accumulate(a32, mA3, mB2, a32); simdgroup_multiply_accumulate(a33, mA3, mB3, a33);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint gm = m0 + a_row, gn = n0 + b_tok;
        const bool valid_m = (gm < p.ne1), valid_n = (gn < p.n_tok);
        device const block_q8_0* w_row = valid_m ? (W + ulong(gm) * n_blocks) : W;
        device const float* x_row = valid_n ? (X + ulong(gn) * p.ne0) : X;
        for (uint ib = 0; ib < n_blocks; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
            if (valid_m) {
                half d = w_row[ib].d;
                half4 w0, w1, w2, w3;
                unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
                unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
                dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (valid_n) {
                device const float4* xv = reinterpret_cast<device const float4*>(x_row + ib * 32 + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]); dstB[2] = half4(xv[2]); dstB[3] = half4(xv[3]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA0, mA1, mA2, mA3, mB0, mB1, mB2, mB3;
                simdgroup_load(mA0, sA + (sg_row +  0) * 40 + kk, 40);
                simdgroup_load(mA1, sA + (sg_row +  8) * 40 + kk, 40);
                simdgroup_load(mA2, sA + (sg_row + 16) * 40 + kk, 40);
                simdgroup_load(mA3, sA + (sg_row + 24) * 40 + kk, 40);
                simdgroup_load(mB0, sB + (sg_col +  0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col +  8) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB2, sB + (sg_col + 16) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB3, sB + (sg_col + 24) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(a00, mA0, mB0, a00); simdgroup_multiply_accumulate(a01, mA0, mB1, a01);
                simdgroup_multiply_accumulate(a02, mA0, mB2, a02); simdgroup_multiply_accumulate(a03, mA0, mB3, a03);
                simdgroup_multiply_accumulate(a10, mA1, mB0, a10); simdgroup_multiply_accumulate(a11, mA1, mB1, a11);
                simdgroup_multiply_accumulate(a12, mA1, mB2, a12); simdgroup_multiply_accumulate(a13, mA1, mB3, a13);
                simdgroup_multiply_accumulate(a20, mA2, mB0, a20); simdgroup_multiply_accumulate(a21, mA2, mB1, a21);
                simdgroup_multiply_accumulate(a22, mA2, mB2, a22); simdgroup_multiply_accumulate(a23, mA2, mB3, a23);
                simdgroup_multiply_accumulate(a30, mA3, mB0, a30); simdgroup_multiply_accumulate(a31, mA3, mB1, a31);
                simdgroup_multiply_accumulate(a32, mA3, mB2, a32); simdgroup_multiply_accumulate(a33, mA3, mB3, a33);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    gemm64_store_tile(a00, sOut, Y, m0, n0, sg_row, sg_col, 0, 0, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a01, sOut, Y, m0, n0, sg_row, sg_col, 0, 1, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a02, sOut, Y, m0, n0, sg_row, sg_col, 0, 2, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a03, sOut, Y, m0, n0, sg_row, sg_col, 0, 3, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a10, sOut, Y, m0, n0, sg_row, sg_col, 1, 0, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a11, sOut, Y, m0, n0, sg_row, sg_col, 1, 1, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a12, sOut, Y, m0, n0, sg_row, sg_col, 1, 2, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a13, sOut, Y, m0, n0, sg_row, sg_col, 1, 3, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a20, sOut, Y, m0, n0, sg_row, sg_col, 2, 0, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a21, sOut, Y, m0, n0, sg_row, sg_col, 2, 1, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a22, sOut, Y, m0, n0, sg_row, sg_col, 2, 2, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a23, sOut, Y, m0, n0, sg_row, sg_col, 2, 3, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a30, sOut, Y, m0, n0, sg_row, sg_col, 3, 0, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a31, sOut, Y, m0, n0, sg_row, sg_col, 3, 1, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a32, sOut, Y, m0, n0, sg_row, sg_col, 3, 2, p.ne1, p.n_tok, p.scale, lane, interior);
    gemm64_store_tile(a33, sOut, Y, m0, n0, sg_row, sg_col, 3, 3, p.ne1, p.n_tok, p.scale, lane, interior);
}

// ============================================================================
// 1b. Hardware simdgroup_matrix Tiled GEMM for BF16 (ssm_beta_alpha, idx_q, idx_k!)
// Tile: BM = 64, BN = 32, BK = 32 (4 SGs, 7.6 KB TG mem). Cuts BF16 prefill ~7x!
// Grid: (ceil(ne1 / 64), ceil(n_tok / 32), 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void gemm_bf16_sg(
    device const uint16_t* W     [[buffer(0)]],
    device const float*    X     [[buffer(1)]],
    device float*          Y     [[buffer(2)]],
    constant GemmParams&   p     [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]],
    uint  sgid                   [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64;
    const uint n0 = tgid.y * 32;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup half sA[64 * 40];
    threadgroup half sB[32 * 40];

    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 16;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row  = tid >> 1;
    const uint a_half = (tid & 1) * 16;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ne1);
    device const uint16_t* w_row = valid_m ? (W + ulong(gm) * p.ne0) : W;

    const uint b_tok = tid >> 2;
    const uint b_k   = (tid & 3) * 8;
    const uint gn = n0 + b_tok;
    const bool valid_n = (gn < p.n_tok);

    for (uint k0 = 0; k0 < p.ne0; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        if (valid_m) {
            device const ushort4* wv = reinterpret_cast<device const ushort4*>(w_row + k0 + a_half);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                ushort4 u = wv[j];
                dstA[j] = half4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
            }
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (valid_n) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(gn) * p.ne0 + k0 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA[4], mB0, mB1;
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
            }
            simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint lr = idx >> 3;
                uint lc = idx &  7;
                uint out_row = m0 + sg_row + r * 8 + lr;
                uint out_tok = n0 + sg_col + c * 8 + lc;
                if (out_row < p.ne1 && out_tok < p.n_tok) {
                    Y[ulong(out_tok) * p.ne1 + out_row] = sOut[idx] * p.scale;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 2. Fused HC down_inject GEMM (Q8_0, ne0=8192, ne1=260 or 256) for prefill!
//    Uses optimal M1 Pro BM=64, BN=32, BK=32 (4 SGs, acc[4][2]) + unbranched
//    interior fast path (~3.6 TFLOPS)!
// ============================================================================
kernel void gemm_q8_0_hc_down_sg(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemmParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64;
    const uint n0 = tgid.y * 32;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.ne0 / QK8_0;

    threadgroup half sA[64 * 40];
    threadgroup half sB[32 * 40];

    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 16;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row  = tid >> 1;
    const uint a_half = (tid & 1) * 16;
    const uint gm = m0 + a_row;
    const uint b_tok = tid >> 2;
    const uint b_k   = (tid & 3) * 8;
    const uint gn = n0 + b_tok;

    if (m0 + 64 <= p.ne1 && n0 + 32 <= p.n_tok) {
        device const block_q8_0* w_row = W + ulong(gm) * n_blocks;
        device const float* x_row = X + ulong(gn) * p.ne0 + b_k;
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);

        for (uint ib = 0; ib < n_blocks; ++ib) {
            const half d = w_row[ib].d;
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
            unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;

            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ib * 32);
            dstB[0] = half4(xv[0]);
            dstB[1] = half4(xv[1]);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA[4], mB0, mB1;
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
                }
                simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const bool valid_m = (gm < p.ne1);
        const bool valid_n = (gn < p.n_tok);
        device const block_q8_0* w_row = valid_m ? (W + ulong(gm) * n_blocks) : W;
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);

        for (uint ib = 0; ib < n_blocks; ++ib) {
            if (valid_m) {
                const half d = w_row[ib].d;
                half4 w0, w1, w2, w3;
                unpack_q8_8_half(w_row[ib].qs + a_half + 0, d, w0, w1);
                unpack_q8_8_half(w_row[ib].qs + a_half + 8, d, w2, w3);
                dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
                dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }

            if (valid_n) {
                device const float4* xv = reinterpret_cast<device const float4*>(
                    X + ulong(gn) * p.ne0 + ib * 32 + b_k);
                dstB[0] = half4(xv[0]);
                dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h);
                dstB[1] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA[4], mB0, mB1;
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
                }
                simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    const uint hc_cnt = p.ne1 - low_rank;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint lr = idx >> 3;
                uint lc = idx &  7;
                uint out_row = m0 + sg_row + r * 8 + lr;
                uint out_tok = n0 + sg_col + c * 8 + lc;
                if (out_row < p.ne1 && out_tok < p.n_tok) {
                    float val = sOut[idx] * p.scale;
                    if (out_row < low_rank) {
                        lo_out[ulong(out_tok) * low_rank + out_row] = silu_f32(val);
                    } else {
                        inject_out[ulong(out_tok) * hc_cnt + (out_row - low_rank)] = val;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3. Hardware FP32 simdgroup_matrix Router + Shared Expert Gate (Prefill!)
// ============================================================================
kernel void gemm_f32_router_sg(
    device const float*       X             [[buffer(0)]],
    device const float*       W_router      [[buffer(1)]],
    device const float*       W_shexp_gate  [[buffer(2)]],
    device float*             router_logits [[buffer(3)]],
    device float*             shexp_gate    [[buffer(4)]],
    constant MoeBucketParams& p             [[buffer(5)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint  lane                              [[thread_index_in_simdgroup]],
    uint  sgid                              [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32;
    const uint n0 = tgid.y * 64;
    if (m0 > p.n_experts || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    threadgroup float sA[32 * 36];
    threadgroup float sB[64 * 36];

    const uint sg_row = (sgid >> 1) * 16;
    const uint sg_col = (sgid &  1) * 32;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint r = 0; r < 2; ++r)
        #pragma unroll
        for (uint c = 0; c < 4; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 2;
    const uint a_sub = (tid & 3) * 8;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm <= p.n_experts);
    device const float* w_row = (gm < p.n_experts) ? (W_router + ulong(gm) * p.hidden) : W_shexp_gate;

    const uint b_tok = tid >> 1;
    const uint b_k   = (tid & 1) * 16;
    const uint gn = n0 + b_tok;
    const bool valid_n = (gn < p.n_tok);

    for (uint k0 = 0; k0 < p.hidden; k0 += 32) {
        threadgroup float4* dstA = reinterpret_cast<threadgroup float4*>(sA + a_row * 36 + a_sub);
        if (valid_m) {
            device const float4* wv = reinterpret_cast<device const float4*>(w_row + k0 + a_sub);
            dstA[0] = wv[0]; dstA[1] = wv[1];
        } else {
            dstA[0] = float4(0.0f); dstA[1] = float4(0.0f);
        }

        threadgroup float4* dstB = reinterpret_cast<threadgroup float4*>(sB + b_tok * 36 + b_k);
        if (valid_n) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(gn) * p.hidden + k0 + b_k);
            dstB[0] = xv[0]; dstB[1] = xv[1]; dstB[2] = xv[2]; dstB[3] = xv[3];
        } else {
            dstB[0] = float4(0.0f); dstB[1] = float4(0.0f); dstB[2] = float4(0.0f); dstB[3] = float4(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 mA[2], mB[4];
            simdgroup_load(mA[0], sA + (sg_row + 0) * 36 + kk, 36);
            simdgroup_load(mA[1], sA + (sg_row + 8) * 36 + kk, 36);
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                simdgroup_load(mB[c], sB + (sg_col + c * 8) * 36 + kk, 36, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint r = 0; r < 2; ++r)
                #pragma unroll
                for (uint c = 0; c < 4; ++c)
                    simdgroup_multiply_accumulate(acc[r][c], mA[r], mB[c], acc[r][c]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = sA + sgid * 64;
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint lr = idx >> 3;
                uint lc = idx &  7;
                uint out_row = m0 + sg_row + r * 8 + lr;
                uint out_tok = n0 + sg_col + c * 8 + lc;
                if (out_tok < p.n_tok) {
                    if (out_row < p.n_experts) {
                        router_logits[ulong(out_tok) * p.n_experts + out_row] = sOut[idx];
                    } else if (out_row == p.n_experts) {
                        shexp_gate[out_tok] = sigmoid_f32(sOut[idx]);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 4. Fused Shared-Expert Gate + Up + SwiGLU Hardware simdgroup_matrix GEMM!
// ============================================================================
kernel void gemm_q8_0_shexp_gu_sg(
    device const block_q8_0*  W_gate [[buffer(0)]],
    device const block_q8_0*  W_up   [[buffer(1)]],
    device const float*       X      [[buffer(2)]],
    device float*             H_out  [[buffer(3)]],
    constant MoeBucketParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32;
    const uint n0 = tgid.y * 32;
    if (m0 >= p.ffn_dim || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.hidden / QK8_0;

    threadgroup half sAg[32 * 40];
    threadgroup half sAu[32 * 40];
    threadgroup half sB[32 * 40];

    const uint sg_row = sgid * 8;
    simdgroup_float8x8 g_acc[4], u_acc[4];
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        g_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row = tid >> 2;
    const uint a_sub = (tid & 3) * 8;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    device const block_q8_0* wg_row = valid_m ? (W_gate + ulong(gm) * n_blocks) : W_gate;
    device const block_q8_0* wu_row = valid_m ? (W_up   + ulong(gm) * n_blocks) : W_up;

    const uint b_tok = tid >> 2;
    const uint b_k   = (tid & 3) * 8;
    const uint gn = n0 + b_tok;
    const bool valid_n = (gn < p.n_tok);

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_sub);
        threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_sub);
        if (valid_m) {
            half4 g0, g1, u0, u1;
            unpack_q8_8_half(wg_row[ib].qs + a_sub, wg_row[ib].d, g0, g1);
            unpack_q8_8_half(wu_row[ib].qs + a_sub, wu_row[ib].d, u0, u1);
            dstAg[0] = g0; dstAg[1] = g1;
            dstAu[0] = u0; dstAu[1] = u1;
        } else {
            dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h);
            dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (valid_n) {
            device const float4* xv = reinterpret_cast<device const float4*>(
                X + ulong(gn) * p.hidden + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mAg, mAu;
            simdgroup_load(mAg, sAg + sg_row * 40 + kk, 40);
            simdgroup_load(mAu, sAu + sg_row * 40 + kk, 40);
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                simdgroup_half8x8 mB;
                simdgroup_load(mB, sB + (c * 8) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(g_acc[c], mAg, mB, g_acc[c]);
                simdgroup_multiply_accumulate(u_acc[c], mAu, mB, u_acc[c]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        simdgroup_store(g_acc[c], sG, 8);
        simdgroup_store(u_acc[c], sU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64; idx += 32) {
            uint lr = idx >> 3;
            uint lc = idx &  7;
            uint out_row = m0 + sg_row + lr;
            uint out_tok = n0 + c * 8 + lc;
            if (out_row < p.ffn_dim && out_tok < p.n_tok) {
                H_out[ulong(out_tok) * p.ffn_dim + out_row] = silu_f32(sG[idx]) * sU[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5. Parallel Deterministic GPU Bucket Sort (dual BN=16 and BN=32 work lists)
//    - 8-SG sliced atomic histograms -> exact cross-SG exclusive scan
//    - simd_prefix_exclusive_sum for expert offsets & tile work lists
//    - 8-way parallel atomic-free scatter preserving exact ascending token order!
// ============================================================================
kernel void moe_bucket_sort_dual(
    device const int32_t*     topk_ids      [[buffer(0)]],
    device uint32_t*          exp_offsets   [[buffer(1)]],
    device uint32_t*          sorted_idx    [[buffer(2)]],
    device uint32_t*          tile_work_16  [[buffer(3)]],
    device uint32_t*          tile_count_16 [[buffer(4)]],
    constant MoeBucketParams& p             [[buffer(5)]],
    device uint32_t*          tile_work_32  [[buffer(6)]],
    device uint32_t*          tile_count_32 [[buffer(7)]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]],
    uint sgid                               [[simdgroup_index_in_threadgroup]]) {
    const uint total = p.n_tok * p.top_k;
    const uint n_exp = p.n_experts;

    threadgroup atomic_uint sg_hist[8 * 256];   // 8 KB: per-SG counts -> per-SG exclusive offsets
    threadgroup uint32_t    exp_cnt[256];       // 1 KB
    threadgroup uint32_t    exp_base[256];      // 1 KB
    threadgroup uint32_t    sg_exp_tot[8];
    threadgroup uint32_t    sg_t16_tot[8];
    threadgroup uint32_t    sg_t32_tot[8];

    for (uint i = tid; i < 8u * 256u; i += 256u) {
        atomic_store_explicit(&sg_hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Divide [0, total) into 8 contiguous slices; each SG counts its slice in parallel.
    const uint chunk = (total + 7u) >> 3;
    const uint s0 = min(total, sgid * chunk);
    const uint s1 = min(total, s0 + chunk);
    for (uint i = s0 + lane; i < s1; i += 32u) {
        uint e = uint(topk_ids[i]);
        if (e < n_exp) {
            atomic_fetch_add_explicit(&sg_hist[sgid * 256u + e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Per expert e=tid: convert sg_hist[0..7][e] to exclusive prefix offsets & compute total count.
    uint my_cnt = 0u;
    if (tid < n_exp) {
        uint run = 0u;
        for (uint s = 0; s < 8u; ++s) {
            uint c = atomic_load_explicit(&sg_hist[s * 256u + tid], memory_order_relaxed);
            atomic_store_explicit(&sg_hist[s * 256u + tid], run, memory_order_relaxed);
            run += c;
        }
        my_cnt = run;
        exp_cnt[tid] = run;
    }

    // 3. Parallel exclusive scan for exp_offsets, tile_work_16, and tile_work_32 across 256 threads.
    const uint my_t16 = (tid < n_exp) ? ((my_cnt + 15u) >> 4) : 0u;
    const uint my_t32 = (tid < n_exp) ? ((my_cnt + 31u) >> 5) : 0u;

    const uint exp_px = simd_prefix_exclusive_sum(my_cnt);
    const uint t16_px = simd_prefix_exclusive_sum(my_t16);
    const uint t32_px = simd_prefix_exclusive_sum(my_t32);
    if (lane == 31u) {
        sg_exp_tot[sgid] = exp_px + my_cnt;
        sg_t16_tot[sgid] = t16_px + my_t16;
        sg_t32_tot[sgid] = t32_px + my_t32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint exp_sg_base = 0u, t16_sg_base = 0u, t32_sg_base = 0u;
    for (uint s = 0; s < sgid; ++s) {
        exp_sg_base += sg_exp_tot[s];
        t16_sg_base += sg_t16_tot[s];
        t32_sg_base += sg_t32_tot[s];
    }

    const uint my_base = exp_sg_base + exp_px;
    if (tid < n_exp) {
        exp_base[tid] = my_base;
        exp_offsets[tid] = my_base;
        const uint t16_off = t16_sg_base + t16_px;
        for (uint s = 0; s < my_t16; ++s) {
            tile_work_16[t16_off + s] = (tid << 16) | (my_base + s * 16u);
        }
        const uint t32_off = t32_sg_base + t32_px;
        for (uint s = 0; s < my_t32; ++s) {
            tile_work_32[t32_off + s] = (tid << 16) | (my_base + s * 32u);
        }
    }
    if (tid == 0) {
        uint tot_e = 0u, tot_16 = 0u, tot_32 = 0u;
        for (uint s = 0; s < 8u; ++s) {
            tot_e  += sg_exp_tot[s];
            tot_16 += sg_t16_tot[s];
            tot_32 += sg_t32_tot[s];
        }
        exp_offsets[n_exp] = tot_e;
        tile_count_16[0] = tot_16;
        tile_count_32[0] = tot_32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. 8-way parallel atomic-free deterministic scatter (exact ascending order within each expert!).
    if (lane == 0) {
        threadgroup uint* my_offs = reinterpret_cast<threadgroup uint*>(sg_hist) + sgid * 256u;
        for (uint i = s0; i < s1; ++i) {
            uint e = uint(topk_ids[i]);
            if (e < n_exp) {
                uint pos = exp_base[e] + my_offs[e]++;
                sorted_idx[pos] = i;
            }
        }
    }
}

// ============================================================================
// 6. HARDWARE simdgroup_matrix Expert-Grouped Gate + Up + SwiGLU!
//    Hybrid dispatch inside each BN=16 work item:
//    - B <= 4 (small/tail buckets): ZERO-BARRIER 32-lane COALESCED half4 GEMV fast path!
//    - B > 4 (5..16): BM=64 BN=16 BK=32 hardware simdgroup_matrix with preloaded
//      super-block scales/qh + 32-bit qs loads + threadgroup sGrid[512]!
// Grid: (ceil(ffn_dim / 64), max_tiles, 1), Threadgroup: (32, 4, 1).
// ============================================================================
inline void moe_gu64_mma_step(
    threadgroup const half* sAg,
    threadgroup const half* sAu,
    threadgroup const half* sB,
    uint sg_row,
    bool has_c1,
    thread simdgroup_float8x8& g00, thread simdgroup_float8x8& g01,
    thread simdgroup_float8x8& g10, thread simdgroup_float8x8& g11,
    thread simdgroup_float8x8& u00, thread simdgroup_float8x8& u01,
    thread simdgroup_float8x8& u10, thread simdgroup_float8x8& u11) {
    #pragma unroll
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 mAg0, mAg1, mAu0, mAu1;
        simdgroup_load(mAg0, sAg + (sg_row + 0) * 40 + kk, 40);
        simdgroup_load(mAg1, sAg + (sg_row + 8) * 40 + kk, 40);
        simdgroup_load(mAu0, sAu + (sg_row + 0) * 40 + kk, 40);
        simdgroup_load(mAu1, sAu + (sg_row + 8) * 40 + kk, 40);

        simdgroup_half8x8 mB0;
        simdgroup_load(mB0, sB + 0 * 40 + kk, 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(g00, mAg0, mB0, g00);
        simdgroup_multiply_accumulate(g10, mAg1, mB0, g10);
        simdgroup_multiply_accumulate(u00, mAu0, mB0, u00);
        simdgroup_multiply_accumulate(u10, mAu1, mB0, u10);

        if (has_c1) {
            simdgroup_half8x8 mB1;
            simdgroup_load(mB1, sB + 8 * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g01, mAg0, mB1, g01);
            simdgroup_multiply_accumulate(g11, mAg1, mB1, g11);
            simdgroup_multiply_accumulate(u01, mAu0, mB1, u01);
            simdgroup_multiply_accumulate(u11, mAu1, mB1, u11);
        }
    }
}

inline void moe_gu64_store_tile(
    simdgroup_float8x8 g_tile,
    simdgroup_float8x8 u_tile,
    threadgroup float* sG_sg,
    threadgroup float* sU_sg,
    threadgroup const uint32_t* sFlat,
    device float* H_exp,
    uint c, uint r_off, uint B, uint m0, uint sg_row, uint ffn_dim, uint lane) {
    simdgroup_store(g_tile, sG_sg, 8);
    simdgroup_store(u_tile, sU_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64; idx += 32) {
        uint lr = idx >> 3;
        uint lc = idx &  7;
        uint col = c * 8 + lc;
        uint out_row = m0 + sg_row + r_off + lr;
        if (col < B && out_row < ffn_dim) {
            H_exp[ulong(sFlat[col]) * ffn_dim + out_row] = silu_f32(sG_sg[idx]) * sU_sg[idx];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast branchless IQ3_S 16-weight unpack using preloaded scales & qh + 32-bit qs load!
inline void unpack_iq3_s_16_preloaded(
    device const block_iq3_s* blk,
    half d, uint sc_all, uint qh_b,
    uint ib, uint a_half,
    threadgroup const half4*   sGridH,
    threadgroup const ushort4* sSignMask,
    threadgroup half4* dst) {
    const uint sc_nib = (sc_all >> (ib * 4)) & 0xFu;
    const half db = d * half(1 + 2 * sc_nib);
    const uint il0 = a_half * 2;
    const uint il1 = il0 + 1;

    // 2-byte aligned 16-bit loads for qs & signs
    device const ushort* qsp = reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il0 * 2);
    const ushort q01 = qsp[0], q23 = qsp[1];
    const ushort s01 = *reinterpret_cast<device const ushort*>(blk->signs + ib * 4 + il0);

    const uint sh0 = 8 - 2 * il0, sh1 = 7 - 2 * il0;
    const uint sh2 = 8 - 2 * il1, sh3 = 7 - 2 * il1;
    const uint s0 = uint(s01) & 0xFFu;
    const uint s1 = uint(s01) >> 8;

    dst[0] = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s0 & 0xFu]) * db;
    dst[1] = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s0 >> 4])   * db;
    dst[2] = as_type<half4>(as_type<ushort4>(sGridH[(uint(q23) & 0xFFu) | ((qh_b << sh2) & 256u)]) | sSignMask[s1 & 0xFu]) * db;
    dst[3] = as_type<half4>(as_type<ushort4>(sGridH[(uint(q23) >> 8)    | ((qh_b << sh3) & 256u)]) | sSignMask[s1 >> 4])   * db;
}

kernel void moe_grouped_gu_iq3_s(
    device const block_iq3_s* W_gate      [[buffer(0)]],
    device const block_iq3_s* W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const uint m0     = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;

    // Total TG SRAM = 5120 + 5120 + 1280 + 4096 + 128 + 128 = 15,872 B (< 16 KB -> 2 TGs/core!)
    threadgroup half     sAg[64 * 40];
    threadgroup half     sAu[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup half4    sGridH[512];
    threadgroup ushort4  sSignMask[16];
    threadgroup uint32_t sFlat[16];
    threadgroup uint32_t sTok[16];

    #pragma unroll
    for (uint i = tid; i < 512; i += 128) sGridH[i] = half4(as_type<uchar4>(kIQ3SGrid[i]));
    if (tid < 16) sSignMask[tid] = ushort4((tid & 1u) << 15, (tid & 2u) << 14, (tid & 4u) << 13, (tid & 8u) << 12);
    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sTok[tid]  = fi / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // FAST PATH for small/tail buckets (B <= 4): 32-lane coalesced half4 GEMV (ZERO MMA waste, 0 inner barriers!)
    if (B <= 4) {
        const uint ib = lane >> 2;
        const uint il = lane & 3;
        const uint elem_off = ib * 32 + il * 8;
        const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;
        const uint t0 = sTok[0];
        const uint t1 = (B > 1) ? sTok[1] : t0;
        const uint t2 = (B > 2) ? sTok[2] : t0;
        const uint t3 = (B > 3) ? sTok[3] : t0;

        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.ffn_dim) break;
            const ulong row_off = ulong(e) * p.ffn_dim * n_sblocks + ulong(row) * n_sblocks;
            device const block_iq3_s* wg = W_gate + row_off;
            device const block_iq3_s* wu = W_up   + row_off;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            for (uint sb = 0; sb < n_sblocks; ++sb) {
                const uint x_off = sb * 256 + elem_off;
                device const float4* xv0 = reinterpret_cast<device const float4*>(X + ulong(t0) * p.hidden + x_off);
                half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
                half4 x1a = half4(0), x1b = half4(0), x2a = half4(0), x2b = half4(0), x3a = half4(0), x3b = half4(0);
                if (B > 1) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t1) * p.hidden + x_off); x1a = half4(xv[0]); x1b = half4(xv[1]); }
                if (B > 2) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t2) * p.hidden + x_off); x2a = half4(xv[0]); x2b = half4(xv[1]); }
                if (B > 3) { device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t3) * p.hidden + x_off); x3a = half4(xv[0]); x3b = half4(xv[1]); }

                // Gate
                {
                    device const block_iq3_s* blk = wg + sb;
                    const uint8_t sc_b = blk->scales[ib >> 1];
                    const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                    const uint qh_b = uint(blk->qh[ib]);
                    const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                    const uint s = uint(blk->signs[ib * 4 + il]);
                    half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                    half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                    g0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), g0);
                    if (B > 1) g1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), g1);
                    if (B > 2) g2 = fma(db, float(dot(wa, x2a) + dot(wb, x2b)), g2);
                    if (B > 3) g3 = fma(db, float(dot(wa, x3a) + dot(wb, x3b)), g3);
                }
                // Up
                {
                    device const block_iq3_s* blk = wu + sb;
                    const uint8_t sc_b = blk->scales[ib >> 1];
                    const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                    const uint qh_b = uint(blk->qh[ib]);
                    const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                    const uint s = uint(blk->signs[ib * 4 + il]);
                    half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                    half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                    u0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), u0);
                    if (B > 1) u1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), u1);
                    if (B > 2) u2 = fma(db, float(dot(wa, x2a) + dot(wb, x2b)), u2);
                    if (B > 3) u3 = fma(db, float(dot(wa, x3a) + dot(wb, x3b)), u3);
                }
            }
            g0 = simd_sum(g0); u0 = simd_sum(u0);
            if (lane == 0) H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(g0) * u0;
            if (B > 1) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0) H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(g1) * u1; }
            if (B > 2) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0) H_exp[ulong(sFlat[2]) * p.ffn_dim + row] = silu_f32(g2) * u2; }
            if (B > 3) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0) H_exp[ulong(sFlat[3]) * p.ffn_dim + row] = silu_f32(g3) * u3; }
        }
        return;
    }

    const bool has_c1 = (B > 8);
    const uint a_row  = tid >> 1;
    const uint a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_iq3_s* wg_row = W_gate + row_off;
    device const block_iq3_s* wu_row = W_up   + row_off;

    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq3_s* bg = wg_row + sb;
        device const block_iq3_s* bu = wu_row + sb;
        half dg = half(0.0h), du = half(0.0h);
        uint sc_g = 0, sc_u = 0;
        ushort4 qh_g = ushort4(0), qh_u = ushort4(0);
        if (valid_m) {
            dg = bg->d; du = bu->d;
            device const ushort* sg_p = reinterpret_cast<device const ushort*>(bg->scales);
            device const ushort* su_p = reinterpret_cast<device const ushort*>(bu->scales);
            sc_g = uint(sg_p[0]) | (uint(sg_p[1]) << 16);
            sc_u = uint(su_p[0]) | (uint(su_p[1]) << 16);
            device const ushort* qhg_p = reinterpret_cast<device const ushort*>(bg->qh);
            device const ushort* qhu_p = reinterpret_cast<device const ushort*>(bu->qh);
            qh_g = ushort4(qhg_p[0], qhg_p[1], qhg_p[2], qhg_p[3]);
            qh_u = ushort4(qhu_p[0], qhu_p[1], qhu_p[2], qhu_p[3]);
        }

        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_half * 16);
            threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_half * 16);
            if (valid_m) {
                uint qhg_b = (qh_g[ib >> 1] >> ((ib & 1) * 8)) & 0xFFu;
                uint qhu_b = (qh_u[ib >> 1] >> ((ib & 1) * 8)) & 0xFFu;
                unpack_iq3_s_16_preloaded(bg, dg, sc_g, qhg_b, ib, a_half, sGridH, sSignMask, dstAg);
                unpack_iq3_s_16_preloaded(bu, du, sc_u, qhu_b, ib, a_half, sGridH, sSignMask, dstAu);
            } else {
                dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
                dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
            }

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (b_tok < B) {
                dstB[0] = half4(*reinterpret_cast<device const float4*>(
                    X + ulong(my_tok) * p.hidden + sb * 256 + ib * 32 + b_k));
            } else {
                dstB[0] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_mma_step(sAg, sAu, sB, sg_row, has_c1, g00, g01, g10, g11, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) {
        moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane);
        moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane);
    }
}

kernel void moe_grouped_gu_iq4_xs(
    device const block_iq4_xs* W_gate     [[buffer(0)]],
    device const block_iq4_xs* W_up       [[buffer(1)]],
    device const float*        X          [[buffer(2)]],
    device const uint32_t*     exp_offsets[[buffer(3)]],
    device const uint32_t*     sorted_idx [[buffer(4)]],
    device float*              H_exp      [[buffer(5)]],
    constant MoeBucketParams&  p          [[buffer(6)]],
    device const uint32_t*     tile_work  [[buffer(7)]],
    device const uint32_t*     tile_count [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const bool has_c1 = (B > 8);

    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;

    const uint a_row  = tid >> 1;
    const uint a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_iq4_xs* wg_row = W_gate + row_off;
    device const block_iq4_xs* wu_row = W_up   + row_off;

    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;

    threadgroup half     sAg[64 * 40];
    threadgroup half     sAu[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup half     sIQ4[16];
    threadgroup uint32_t sFlat[16];
    threadgroup uint32_t sTok[16];

    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sTok[tid]  = fi / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq4_xs* bg = wg_row + sb;
        device const block_iq4_xs* bu = wu_row + sb;
        half dg = half(0.0h), du = half(0.0h);
        uint sh_g = 0, sl_g = 0, sh_u = 0, sl_u = 0;
        if (valid_m) {
            dg = bg->d; sh_g = bg->scales_h;
            device const ushort* pslg = reinterpret_cast<device const ushort*>(bg->scales_l);
            sl_g = uint(pslg[0]) | (uint(pslg[1]) << 16);
            du = bu->d; sh_u = bu->scales_h;
            device const ushort* pslu = reinterpret_cast<device const ushort*>(bu->scales_l);
            sl_u = uint(pslu[0]) | (uint(pslu[1]) << 16);
        }
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* gLo = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_half * 8);
            threadgroup half4* gHi = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + 16 + a_half * 8);
            threadgroup half4* uLo = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_half * 8);
            threadgroup half4* uHi = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + 16 + a_half * 8);
            if (valid_m) {
                const int lsg = int(((sl_g >> (ib * 4)) & 0xFu) | (((sh_g >> (2 * ib)) & 3u) << 4));
                const half dlg = dg * half(lsg - 32);
                const ushort4 qg = *reinterpret_cast<device const ushort4*>(bg->qs + ib * 16 + a_half * 8);
                gLo[0] = half4(sIQ4[qg.x & 0xFu], sIQ4[(qg.x >> 8) & 0xFu], sIQ4[qg.y & 0xFu], sIQ4[(qg.y >> 8) & 0xFu]) * dlg;
                gLo[1] = half4(sIQ4[qg.z & 0xFu], sIQ4[(qg.z >> 8) & 0xFu], sIQ4[qg.w & 0xFu], sIQ4[(qg.w >> 8) & 0xFu]) * dlg;
                gHi[0] = half4(sIQ4[(qg.x >> 4) & 0xFu], sIQ4[qg.x >> 12], sIQ4[(qg.y >> 4) & 0xFu], sIQ4[qg.y >> 12]) * dlg;
                gHi[1] = half4(sIQ4[(qg.z >> 4) & 0xFu], sIQ4[qg.z >> 12], sIQ4[(qg.w >> 4) & 0xFu], sIQ4[qg.w >> 12]) * dlg;

                const int lsu = int(((sl_u >> (ib * 4)) & 0xFu) | (((sh_u >> (2 * ib)) & 3u) << 4));
                const half dlu = du * half(lsu - 32);
                const ushort4 qu = *reinterpret_cast<device const ushort4*>(bu->qs + ib * 16 + a_half * 8);
                uLo[0] = half4(sIQ4[qu.x & 0xFu], sIQ4[(qu.x >> 8) & 0xFu], sIQ4[qu.y & 0xFu], sIQ4[(qu.y >> 8) & 0xFu]) * dlu;
                uLo[1] = half4(sIQ4[qu.z & 0xFu], sIQ4[(qu.z >> 8) & 0xFu], sIQ4[qu.w & 0xFu], sIQ4[(qu.w >> 8) & 0xFu]) * dlu;
                uHi[0] = half4(sIQ4[(qu.x >> 4) & 0xFu], sIQ4[qu.x >> 12], sIQ4[(qu.y >> 4) & 0xFu], sIQ4[qu.y >> 12]) * dlu;
                uHi[1] = half4(sIQ4[(qu.z >> 4) & 0xFu], sIQ4[qu.z >> 12], sIQ4[(qu.w >> 4) & 0xFu], sIQ4[qu.w >> 12]) * dlu;
            } else {
                gLo[0] = half4(0.0h); gLo[1] = half4(0.0h); gHi[0] = half4(0.0h); gHi[1] = half4(0.0h);
                uLo[0] = half4(0.0h); uLo[1] = half4(0.0h); uHi[0] = half4(0.0h); uHi[1] = half4(0.0h);
            }

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (b_tok < B) {
                dstB[0] = half4(*reinterpret_cast<device const float4*>(
                    X + ulong(my_tok) * p.hidden + sb * 256 + ib * 32 + b_k));
            } else {
                dstB[0] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_mma_step(sAg, sAu, sB, sg_row, has_c1, g00, g01, g10, g11, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) {
        moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane);
        moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane);
    }
}

kernel void moe_grouped_gu_q8_0(
    device const block_q8_0*  W_gate      [[buffer(0)]],
    device const block_q8_0*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const bool has_c1 = (B > 8);

    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.hidden / QK8_0;
    const uint sg_row = sgid * 16;

    const uint a_row  = tid >> 1;
    const uint a_half = (tid & 1) * 16;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_blocks + ulong(gm) * n_blocks) : 0;
    device const block_q8_0* wg_row = W_gate + row_off;
    device const block_q8_0* wu_row = W_up   + row_off;

    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;

    threadgroup half     sAg[64 * 40];
    threadgroup half     sAu[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup uint32_t sFlat[16];
    threadgroup uint32_t sTok[16];

    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sTok[tid]  = fi / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_half);
        threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_half);
        if (valid_m) {
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(wg_row[ib].qs + a_half + 0, wg_row[ib].d, w0, w1);
            unpack_q8_8_half(wg_row[ib].qs + a_half + 8, wg_row[ib].d, w2, w3);
            dstAg[0] = w0; dstAg[1] = w1; dstAg[2] = w2; dstAg[3] = w3;

            unpack_q8_8_half(wu_row[ib].qs + a_half + 0, wu_row[ib].d, w0, w1);
            unpack_q8_8_half(wu_row[ib].qs + a_half + 8, wu_row[ib].d, w2, w3);
            dstAu[0] = w0; dstAu[1] = w1; dstAu[2] = w2; dstAu[3] = w3;
        } else {
            dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
            dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (b_tok < B) {
            dstB[0] = half4(*reinterpret_cast<device const float4*>(
                X + ulong(my_tok) * p.hidden + ib * 32 + b_k));
        } else {
            dstB[0] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_gu64_mma_step(sAg, sAu, sB, sg_row, has_c1, g00, g01, g10, g11, u00, u01, u10, u11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) {
        moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane);
        moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane);
    }
}

// ============================================================================
// 6b. ZERO-SPILL SCALAR BN=32 Expert-Grouped Gate + Up + SwiGLU!
//     sg_row = sgid * 16 keeps ALL 4 SGs 100% active for ANY B=5..32!
//     sAg[64*36] + sAu[64*36] + sB[32*36] + sGridH[512] + sSignMask[16] = 16,000 B (< 16 KB!)
//     Cuts IQ3_S/IQ4_XS/Q8_0 weight dequantization in HALF on all experts with > 16 tokens!
// ============================================================================
inline void moe_gu64_bn32_mma_step(
    threadgroup const half* sAg,
    threadgroup const half* sAu,
    threadgroup const half* sB,
    uint sg_row, bool has_c1, bool has_c2, bool has_c3,
    thread simdgroup_float8x8& g00, thread simdgroup_float8x8& g10,
    thread simdgroup_float8x8& g01, thread simdgroup_float8x8& g11,
    thread simdgroup_float8x8& g02, thread simdgroup_float8x8& g12,
    thread simdgroup_float8x8& g03, thread simdgroup_float8x8& g13,
    thread simdgroup_float8x8& u00, thread simdgroup_float8x8& u10,
    thread simdgroup_float8x8& u01, thread simdgroup_float8x8& u11,
    thread simdgroup_float8x8& u02, thread simdgroup_float8x8& u12,
    thread simdgroup_float8x8& u03, thread simdgroup_float8x8& u13) {
    #pragma unroll
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 mAg0, mAg1, mAu0, mAu1, mB;
        simdgroup_load(mAg0, sAg + (sg_row + 0) * 36 + kk, 36);
        simdgroup_load(mAg1, sAg + (sg_row + 8) * 36 + kk, 36);
        simdgroup_load(mAu0, sAu + (sg_row + 0) * 36 + kk, 36);
        simdgroup_load(mAu1, sAu + (sg_row + 8) * 36 + kk, 36);

        simdgroup_load(mB, sB + 0 * 36 + kk, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(g00, mAg0, mB, g00); simdgroup_multiply_accumulate(g10, mAg1, mB, g10);
        simdgroup_multiply_accumulate(u00, mAu0, mB, u00); simdgroup_multiply_accumulate(u10, mAu1, mB, u10);
        if (has_c1) {
            simdgroup_load(mB, sB + 8 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g01, mAg0, mB, g01); simdgroup_multiply_accumulate(g11, mAg1, mB, g11);
            simdgroup_multiply_accumulate(u01, mAu0, mB, u01); simdgroup_multiply_accumulate(u11, mAu1, mB, u11);
        }
        if (has_c2) {
            simdgroup_load(mB, sB + 16 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g02, mAg0, mB, g02); simdgroup_multiply_accumulate(g12, mAg1, mB, g12);
            simdgroup_multiply_accumulate(u02, mAu0, mB, u02); simdgroup_multiply_accumulate(u12, mAu1, mB, u12);
        }
        if (has_c3) {
            simdgroup_load(mB, sB + 24 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g03, mAg0, mB, g03); simdgroup_multiply_accumulate(g13, mAg1, mB, g13);
            simdgroup_multiply_accumulate(u03, mAu0, mB, u03); simdgroup_multiply_accumulate(u13, mAu1, mB, u13);
        }
    }
}

kernel void moe_grouped_gu_bn32_iq3_s(
    device const block_iq3_s* W_gate      [[buffer(0)]],
    device const block_iq3_s* W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sMem[5760];  // 11,520 B: aliased as sAg/sAu/sB (MMA) or staged sX (B<=4 tail)
    threadgroup half*    sAg = sMem;
    threadgroup half*    sAu = sMem + 2304;
    threadgroup half*    sB  = sMem + 4608;
    threadgroup half4    sGridH[512];
    threadgroup ushort4  sSignMask[16];
    threadgroup uint32_t sFlat[32];
    threadgroup uint32_t sTok[32];

    #pragma unroll
    for (uint i = tid; i < 512; i += 128) sGridH[i] = half4(as_type<uchar4>(kIQ3SGrid[i]));
    if (tid < 16) sSignMask[tid] = ushort4((tid & 1u) << 15, (tid & 2u) << 14, (tid & 4u) << 13, (tid & 8u) << 12);
    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sTok[tid]  = fi / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (B <= 4 && p.hidden == 2048u) {
        // Stage X once in sMem (zero extra TG mem, eliminates 16x redundant global X reads!)
        // B<=2: 1 pass (B*2048 <= 4096 halfs). B=3,4: 2 passes of 1024 halfs/tok + TG partial sums.
        const uint ib = lane >> 2, il = lane & 3;
        const uint x4_base = (ib * 32u + il * 8u) >> 2;
        const uint sh0 = 8 - 2 * il, sh1 = 7 - 2 * il;

        if (B <= 2u) {
            for (uint b = 0; b < B; ++b) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(sTok[b]) * 2048u);
                threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(sMem + b * 2048u);
                #pragma unroll
                for (uint i = tid; i < 512u; i += 128u) sx4[i] = half4(xv[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half4* sX0 = reinterpret_cast<threadgroup const half4*>(sMem);
            threadgroup const half4* sX1 = reinterpret_cast<threadgroup const half4*>(sMem + 2048u);
            for (uint r = 0; r < 16; ++r) {
                const uint row = m0 + sg_row + r;
                if (row >= p.ffn_dim) break;
                const ulong row_off = ulong(e) * p.ffn_dim * 8u + ulong(row) * 8u;
                device const block_iq3_s* wg = W_gate + row_off;
                device const block_iq3_s* wu = W_up   + row_off;
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                for (uint sb = 0; sb < 8u; ++sb) {
                    const uint xo = sb * 64u + x4_base;
                    half4 x0a = sX0[xo], x0b = sX0[xo + 1u];
                    half4 x1a = (B > 1u) ? sX1[xo] : half4(0.0h);
                    half4 x1b = (B > 1u) ? sX1[xo + 1u] : half4(0.0h);
                    {
                        device const block_iq3_s* blk = wg + sb;
                        const uint8_t sc_b = blk->scales[ib >> 1];
                        const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                        const uint qh_b = uint(blk->qh[ib]);
                        const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                        const uint s = uint(blk->signs[ib * 4 + il]);
                        half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                        half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                        g0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), g0);
                        if (B > 1u) g1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), g1);
                    }
                    {
                        device const block_iq3_s* blk = wu + sb;
                        const uint8_t sc_b = blk->scales[ib >> 1];
                        const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                        const uint qh_b = uint(blk->qh[ib]);
                        const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                        const uint s = uint(blk->signs[ib * 4 + il]);
                        half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                        half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                        u0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), u0);
                        if (B > 1u) u1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), u1);
                    }
                }
                g0 = simd_sum(g0); u0 = simd_sum(u0);
                if (lane == 0) H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(g0) * u0;
                if (B > 1u) {
                    g1 = simd_sum(g1); u1 = simd_sum(u1);
                    if (lane == 0) H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(g1) * u1;
                }
            }
            return;
        }

        // B == 3 or 4: 2 passes over 4 super-blocks (1024 halfs/tok), partial sums in sMem[4096..5119] (512 floats)
        threadgroup float* sPartG = reinterpret_cast<threadgroup float*>(sMem + 4096u);  // [64, 4]
        threadgroup float* sPartU = reinterpret_cast<threadgroup float*>(sMem + 4608u);  // [64, 4]
        for (uint half_i = 0; half_i < 2u; ++half_i) {
            const uint sb0 = half_i * 4u;
            const uint k_off = half_i * 1024u;
            for (uint b = 0; b < B; ++b) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(sTok[b]) * 2048u + k_off);
                threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(sMem + b * 1024u);
                #pragma unroll
                for (uint i = tid; i < 256u; i += 128u) sx4[i] = half4(xv[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0; r < 16; ++r) {
                const uint r_local = sg_row + r;
                const uint row = m0 + r_local;
                if (row >= p.ffn_dim) break;
                const ulong row_off = ulong(e) * p.ffn_dim * 8u + ulong(row) * 8u;
                device const block_iq3_s* wg = W_gate + row_off + sb0;
                device const block_iq3_s* wu = W_up   + row_off + sb0;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                for (uint sb = 0; sb < 4u; ++sb) {
                    const uint xo = sb * 64u + x4_base;
                    half4 x0a = reinterpret_cast<threadgroup const half4*>(sMem + 0u    )[xo];
                    half4 x0b = reinterpret_cast<threadgroup const half4*>(sMem + 0u    )[xo + 1u];
                    half4 x1a = reinterpret_cast<threadgroup const half4*>(sMem + 1024u )[xo];
                    half4 x1b = reinterpret_cast<threadgroup const half4*>(sMem + 1024u )[xo + 1u];
                    half4 x2a = reinterpret_cast<threadgroup const half4*>(sMem + 2048u )[xo];
                    half4 x2b = reinterpret_cast<threadgroup const half4*>(sMem + 2048u )[xo + 1u];
                    half4 x3a = (B > 3u) ? reinterpret_cast<threadgroup const half4*>(sMem + 3072u)[xo] : half4(0.0h);
                    half4 x3b = (B > 3u) ? reinterpret_cast<threadgroup const half4*>(sMem + 3072u)[xo + 1u] : half4(0.0h);
                    {
                        device const block_iq3_s* blk = wg + sb;
                        const uint8_t sc_b = blk->scales[ib >> 1];
                        const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                        const uint qh_b = uint(blk->qh[ib]);
                        const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                        const uint s = uint(blk->signs[ib * 4 + il]);
                        half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                        half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                        g0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), g0);
                        g1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), g1);
                        g2 = fma(db, float(dot(wa, x2a) + dot(wb, x2b)), g2);
                        if (B > 3u) g3 = fma(db, float(dot(wa, x3a) + dot(wb, x3b)), g3);
                    }
                    {
                        device const block_iq3_s* blk = wu + sb;
                        const uint8_t sc_b = blk->scales[ib >> 1];
                        const float db = float(blk->d) * float(1 + 2 * ((ib & 1) ? (sc_b >> 4) : (sc_b & 0xF)));
                        const uint qh_b = uint(blk->qh[ib]);
                        const ushort q01 = *reinterpret_cast<device const ushort*>(blk->qs + ib * 8 + il * 2);
                        const uint s = uint(blk->signs[ib * 4 + il]);
                        half4 wa = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) & 0xFFu) | ((qh_b << sh0) & 256u)]) | sSignMask[s & 0xFu]);
                        half4 wb = as_type<half4>(as_type<ushort4>(sGridH[(uint(q01) >> 8)    | ((qh_b << sh1) & 256u)]) | sSignMask[s >> 4]);
                        u0 = fma(db, float(dot(wa, x0a) + dot(wb, x0b)), u0);
                        u1 = fma(db, float(dot(wa, x1a) + dot(wb, x1b)), u1);
                        u2 = fma(db, float(dot(wa, x2a) + dot(wb, x2b)), u2);
                        if (B > 3u) u3 = fma(db, float(dot(wa, x3a) + dot(wb, x3b)), u3);
                    }
                }
                g0 = simd_sum(g0); u0 = simd_sum(u0);
                g1 = simd_sum(g1); u1 = simd_sum(u1);
                g2 = simd_sum(g2); u2 = simd_sum(u2);
                if (B > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }
                if (lane == 0) {
                    const uint po = r_local * 4u;
                    if (half_i == 0u) {
                        sPartG[po + 0u] = g0; sPartU[po + 0u] = u0;
                        sPartG[po + 1u] = g1; sPartU[po + 1u] = u1;
                        sPartG[po + 2u] = g2; sPartU[po + 2u] = u2;
                        if (B > 3u) { sPartG[po + 3u] = g3; sPartU[po + 3u] = u3; }
                    } else {
                        H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(sPartG[po + 0u] + g0) * (sPartU[po + 0u] + u0);
                        H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(sPartG[po + 1u] + g1) * (sPartU[po + 1u] + u1);
                        H_exp[ulong(sFlat[2]) * p.ffn_dim + row] = silu_f32(sPartG[po + 2u] + g2) * (sPartU[po + 2u] + u2);
                        if (B > 3u) {
                            H_exp[ulong(sFlat[3]) * p.ffn_dim + row] = silu_f32(sPartG[po + 3u] + g3) * (sPartU[po + 3u] + u3);
                        }
                    }
                }
            }
            if (half_i == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong exp_row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_iq3_s* wg_row = W_gate + exp_row_off;
    device const block_iq3_s* wu_row = W_up   + exp_row_off;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq3_s* bg = wg_row + sb;
        device const block_iq3_s* bu = wu_row + sb;
        half dg = 0.0h, du = 0.0h; uint scg = 0, scu = 0; ushort4 qhg = ushort4(0), qhu = ushort4(0);
        if (valid_m) {
            dg = bg->d; du = bu->d;
            device const ushort* sgp = reinterpret_cast<device const ushort*>(bg->scales);
            device const ushort* sup = reinterpret_cast<device const ushort*>(bu->scales);
            scg = uint(sgp[0]) | (uint(sgp[1]) << 16);
            scu = uint(sup[0]) | (uint(sup[1]) << 16);
            device const ushort* qgp = reinterpret_cast<device const ushort*>(bg->qh);
            device const ushort* qup = reinterpret_cast<device const ushort*>(bu->qh);
            qhg = ushort4(qgp[0], qgp[1], qgp[2], qgp[3]);
            qhu = ushort4(qup[0], qup[1], qup[2], qup[3]);
        }
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 36 + a_half * 16);
            threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 36 + a_half * 16);
            if (valid_m) {
                uint qh_g = (qhg[ib >> 1] >> ((ib & 1) * 8)) & 0xFFu;
                uint qh_u = (qhu[ib >> 1] >> ((ib & 1) * 8)) & 0xFFu;
                unpack_iq3_s_16_preloaded(bg, dg, scg, qh_g, ib, a_half, sGridH, sSignMask, dstAg);
                unpack_iq3_s_16_preloaded(bu, du, scu, qh_u, ib, a_half, sGridH, sSignMask, dstAu);
            } else {
                dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
                dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
            if (b_tok < B) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(my_tok) * p.hidden + sb * 256 + ib * 32 + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_bn32_mma_step(sAg, sAu, sB, sg_row, has_c1, has_c2, has_c3,
                                   g00, g10, g01, g11, g02, g12, g03, g13,
                                   u00, u10, u01, u11, u02, u12, u03, u13);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) { moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c2) { moe_gu64_store_tile(g02, u02, sG, sU, sFlat, H_exp, 2, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g12, u12, sG, sU, sFlat, H_exp, 2, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c3) { moe_gu64_store_tile(g03, u03, sG, sU, sFlat, H_exp, 3, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g13, u13, sG, sU, sFlat, H_exp, 3, 8, B, m0, sg_row, p.ffn_dim, lane); }
}

kernel void moe_grouped_gu_bn32_iq4_xs(
    device const block_iq4_xs* W_gate     [[buffer(0)]],
    device const block_iq4_xs* W_up       [[buffer(1)]],
    device const float*        X          [[buffer(2)]],
    device const uint32_t*     exp_offsets[[buffer(3)]],
    device const uint32_t*     sorted_idx [[buffer(4)]],
    device float*              H_exp      [[buffer(5)]],
    constant MoeBucketParams&  p          [[buffer(6)]],
    device const uint32_t*     tile_work  [[buffer(7)]],
    device const uint32_t*     tile_count [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_iq4_xs* wg_row = W_gate + row_off;
    device const block_iq4_xs* wu_row = W_up   + row_off;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;

    threadgroup half     sMem[5760];
    threadgroup half*    sAg = sMem;
    threadgroup half*    sAu = sMem + 2304;
    threadgroup half*    sB  = sMem + 4608;
    threadgroup half     sIQ4[16];
    threadgroup uint32_t sFlat[32];
    threadgroup uint32_t sTok[32];

    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sTok[tid] = fi / p.top_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Preload scales/d once per super-block
    if (B <= 4 && p.hidden == 2048u) {
        const uint ib = lane >> 2, il = lane & 3;
        const uint q_off = ib * 16u + il * 4u;
        const uint lo4 = (ib * 32u + il * 4u) >> 2;
        const uint hi4 = (ib * 32u + 16u + il * 4u) >> 2;
        if (B <= 2u) {
            for (uint b = 0; b < B; ++b) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(sTok[b]) * 2048u);
                threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(sMem + b * 2048u);
                #pragma unroll
                for (uint i = tid; i < 512u; i += 128u) sx4[i] = half4(xv[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half4* sX0 = reinterpret_cast<threadgroup const half4*>(sMem);
            threadgroup const half4* sX1 = reinterpret_cast<threadgroup const half4*>(sMem + 2048u);
            for (uint r = 0; r < 16; ++r) {
                const uint row = m0 + sg_row + r;
                if (row >= p.ffn_dim) break;
                const ulong r_off = ulong(e) * p.ffn_dim * 8u + ulong(row) * 8u;
                device const block_iq4_xs* wg = W_gate + r_off;
                device const block_iq4_xs* wu = W_up   + r_off;
                float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
                for (uint sb = 0; sb < 8u; ++sb) {
                    const uint xo = sb * 64u;
                    half4 x0l = sX0[xo + lo4], x0h = sX0[xo + hi4];
                    half4 x1l = (B > 1u) ? sX1[xo + lo4] : half4(0.0h);
                    half4 x1h = (B > 1u) ? sX1[xo + hi4] : half4(0.0h);
                    {
                        device const block_iq4_xs* blk = wg + sb;
                        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                        const float dl = float(blk->d) * float(ls - 32);
                        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                        g0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), g0);
                        if (B > 1u) g1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), g1);
                    }
                    {
                        device const block_iq4_xs* blk = wu + sb;
                        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                        const float dl = float(blk->d) * float(ls - 32);
                        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                        u0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), u0);
                        if (B > 1u) u1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), u1);
                    }
                }
                g0 = simd_sum(g0); u0 = simd_sum(u0);
                if (lane == 0) H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(g0) * u0;
                if (B > 1u) {
                    g1 = simd_sum(g1); u1 = simd_sum(u1);
                    if (lane == 0) H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(g1) * u1;
                }
            }
            return;
        }
        // B == 3 or 4: 2 passes over 4 super-blocks (1024 halfs/tok), partial sums in sMem[4096..5119] (512 floats)
        threadgroup float* sPartG = reinterpret_cast<threadgroup float*>(sMem + 4096u);
        threadgroup float* sPartU = reinterpret_cast<threadgroup float*>(sMem + 4608u);
        for (uint half_i = 0; half_i < 2u; ++half_i) {
            const uint sb0 = half_i * 4u, k_off = half_i * 1024u;
            for (uint b = 0; b < B; ++b) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(sTok[b]) * 2048u + k_off);
                threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(sMem + b * 1024u);
                #pragma unroll
                for (uint i = tid; i < 256u; i += 128u) sx4[i] = half4(xv[i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 16; ++r) {
                const uint r_local = sg_row + r;
                const uint row = m0 + r_local;
                if (row >= p.ffn_dim) break;
                const ulong r_off = ulong(e) * p.ffn_dim * 8u + ulong(row) * 8u + sb0;
                device const block_iq4_xs* wg = W_gate + r_off;
                device const block_iq4_xs* wu = W_up   + r_off;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                for (uint sb = 0; sb < 4u; ++sb) {
                    const uint xo = sb * 64u;
                    half4 x0l = reinterpret_cast<threadgroup const half4*>(sMem + 0u   )[xo + lo4];
                    half4 x0h = reinterpret_cast<threadgroup const half4*>(sMem + 0u   )[xo + hi4];
                    half4 x1l = reinterpret_cast<threadgroup const half4*>(sMem + 1024u)[xo + lo4];
                    half4 x1h = reinterpret_cast<threadgroup const half4*>(sMem + 1024u)[xo + hi4];
                    half4 x2l = reinterpret_cast<threadgroup const half4*>(sMem + 2048u)[xo + lo4];
                    half4 x2h = reinterpret_cast<threadgroup const half4*>(sMem + 2048u)[xo + hi4];
                    half4 x3l = (B > 3u) ? reinterpret_cast<threadgroup const half4*>(sMem + 3072u)[xo + lo4] : half4(0.0h);
                    half4 x3h = (B > 3u) ? reinterpret_cast<threadgroup const half4*>(sMem + 3072u)[xo + hi4] : half4(0.0h);
                    {
                        device const block_iq4_xs* blk = wg + sb;
                        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                        const float dl = float(blk->d) * float(ls - 32);
                        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                        g0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), g0);
                        g1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), g1);
                        g2 = fma(dl, float(dot(wl, x2l) + dot(wh, x2h)), g2);
                        if (B > 3u) g3 = fma(dl, float(dot(wl, x3l) + dot(wh, x3h)), g3);
                    }
                    {
                        device const block_iq4_xs* blk = wu + sb;
                        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                        const float dl = float(blk->d) * float(ls - 32);
                        const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                        half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                        half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                        u0 = fma(dl, float(dot(wl, x0l) + dot(wh, x0h)), u0);
                        u1 = fma(dl, float(dot(wl, x1l) + dot(wh, x1h)), u1);
                        u2 = fma(dl, float(dot(wl, x2l) + dot(wh, x2h)), u2);
                        if (B > 3u) u3 = fma(dl, float(dot(wl, x3l) + dot(wh, x3h)), u3);
                    }
                }
                g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
                g2 = simd_sum(g2); u2 = simd_sum(u2); if (B > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }
                if (lane == 0) {
                    const uint po = r_local * 4u;
                    if (half_i == 0u) {
                        sPartG[po + 0u] = g0; sPartU[po + 0u] = u0;
                        sPartG[po + 1u] = g1; sPartU[po + 1u] = u1;
                        sPartG[po + 2u] = g2; sPartU[po + 2u] = u2;
                        if (B > 3u) { sPartG[po + 3u] = g3; sPartU[po + 3u] = u3; }
                    } else {
                        H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(sPartG[po + 0u] + g0) * (sPartU[po + 0u] + u0);
                        H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(sPartG[po + 1u] + g1) * (sPartU[po + 1u] + u1);
                        H_exp[ulong(sFlat[2]) * p.ffn_dim + row] = silu_f32(sPartG[po + 2u] + g2) * (sPartU[po + 2u] + u2);
                        if (B > 3u) H_exp[ulong(sFlat[3]) * p.ffn_dim + row] = silu_f32(sPartG[po + 3u] + g3) * (sPartU[po + 3u] + u3);
                    }
                }
            }
            if (half_i == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq4_xs* bg = wg_row + sb;
        device const block_iq4_xs* bu = wu_row + sb;
        half dg = 0.0h, du = 0.0h; uint sh_g = 0, sl_g = 0, sh_u = 0, sl_u = 0;
        if (valid_m) {
            dg = bg->d; sh_g = bg->scales_h;
            device const ushort* pslg = reinterpret_cast<device const ushort*>(bg->scales_l); sl_g = uint(pslg[0]) | (uint(pslg[1]) << 16);
            du = bu->d; sh_u = bu->scales_h;
            device const ushort* pslu = reinterpret_cast<device const ushort*>(bu->scales_l); sl_u = uint(pslu[0]) | (uint(pslu[1]) << 16);
        }
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* gLo = reinterpret_cast<threadgroup half4*>(sAg + a_row * 36 + a_half * 8);
            threadgroup half4* gHi = reinterpret_cast<threadgroup half4*>(sAg + a_row * 36 + 16 + a_half * 8);
            threadgroup half4* uLo = reinterpret_cast<threadgroup half4*>(sAu + a_row * 36 + a_half * 8);
            threadgroup half4* uHi = reinterpret_cast<threadgroup half4*>(sAu + a_row * 36 + 16 + a_half * 8);
            if (valid_m) {
                const int lsg = int(((sl_g >> (ib * 4)) & 0xFu) | (((sh_g >> (2 * ib)) & 3u) << 4));
                const half dlg = dg * half(lsg - 32);
                const ushort4 qg = *reinterpret_cast<device const ushort4*>(bg->qs + ib * 16 + a_half * 8);
                gLo[0] = half4(sIQ4[qg.x & 0xFu], sIQ4[(qg.x >> 8) & 0xFu], sIQ4[qg.y & 0xFu], sIQ4[(qg.y >> 8) & 0xFu]) * dlg;
                gLo[1] = half4(sIQ4[qg.z & 0xFu], sIQ4[(qg.z >> 8) & 0xFu], sIQ4[qg.w & 0xFu], sIQ4[(qg.w >> 8) & 0xFu]) * dlg;
                gHi[0] = half4(sIQ4[(qg.x >> 4) & 0xFu], sIQ4[qg.x >> 12], sIQ4[(qg.y >> 4) & 0xFu], sIQ4[qg.y >> 12]) * dlg;
                gHi[1] = half4(sIQ4[(qg.z >> 4) & 0xFu], sIQ4[qg.z >> 12], sIQ4[(qg.w >> 4) & 0xFu], sIQ4[qg.w >> 12]) * dlg;

                const int lsu = int(((sl_u >> (ib * 4)) & 0xFu) | (((sh_u >> (2 * ib)) & 3u) << 4));
                const half dlu = du * half(lsu - 32);
                const ushort4 qu = *reinterpret_cast<device const ushort4*>(bu->qs + ib * 16 + a_half * 8);
                uLo[0] = half4(sIQ4[qu.x & 0xFu], sIQ4[(qu.x >> 8) & 0xFu], sIQ4[qu.y & 0xFu], sIQ4[(qu.y >> 8) & 0xFu]) * dlu;
                uLo[1] = half4(sIQ4[qu.z & 0xFu], sIQ4[(qu.z >> 8) & 0xFu], sIQ4[qu.w & 0xFu], sIQ4[(qu.w >> 8) & 0xFu]) * dlu;
                uHi[0] = half4(sIQ4[(qu.x >> 4) & 0xFu], sIQ4[qu.x >> 12], sIQ4[(qu.y >> 4) & 0xFu], sIQ4[qu.y >> 12]) * dlu;
                uHi[1] = half4(sIQ4[(qu.z >> 4) & 0xFu], sIQ4[qu.z >> 12], sIQ4[(qu.w >> 4) & 0xFu], sIQ4[qu.w >> 12]) * dlu;
            } else {
                gLo[0] = half4(0.0h); gLo[1] = half4(0.0h); gHi[0] = half4(0.0h); gHi[1] = half4(0.0h);
                uLo[0] = half4(0.0h); uLo[1] = half4(0.0h); uHi[0] = half4(0.0h); uHi[1] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
            if (b_tok < B) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(my_tok) * p.hidden + sb * 256 + ib * 32 + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_bn32_mma_step(sAg, sAu, sB, sg_row, has_c1, has_c2, has_c3,
                                   g00, g10, g01, g11, g02, g12, g03, g13,
                                   u00, u10, u01, u11, u02, u12, u03, u13);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) { moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c2) { moe_gu64_store_tile(g02, u02, sG, sU, sFlat, H_exp, 2, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g12, u12, sG, sU, sFlat, H_exp, 2, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c3) { moe_gu64_store_tile(g03, u03, sG, sU, sFlat, H_exp, 3, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g13, u13, sG, sU, sFlat, H_exp, 3, 8, B, m0, sg_row, p.ffn_dim, lane); }
}

kernel void moe_grouped_gu_bn32_q8_0(
    device const block_q8_0*  W_gate      [[buffer(0)]],
    device const block_q8_0*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.hidden / QK8_0;
    const uint sg_row = sgid * 16;
    const uint a_row = tid >> 1, a_half = (tid & 1) * 16;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_blocks + ulong(gm) * n_blocks) : 0;
    device const block_q8_0* wg_row = W_gate + row_off;
    device const block_q8_0* wu_row = W_up   + row_off;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;

    threadgroup half     sAg[64 * 36];
    threadgroup half     sAu[64 * 36];
    threadgroup half     sB[32 * 36];
    threadgroup uint32_t sFlat[32];
    threadgroup uint32_t sTok[32];

    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sTok[tid] = fi / p.top_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 36 + a_half);
        threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 36 + a_half);
        if (valid_m) {
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(wg_row[ib].qs + a_half + 0, wg_row[ib].d, w0, w1);
            unpack_q8_8_half(wg_row[ib].qs + a_half + 8, wg_row[ib].d, w2, w3);
            dstAg[0] = w0; dstAg[1] = w1; dstAg[2] = w2; dstAg[3] = w3;

            unpack_q8_8_half(wu_row[ib].qs + a_half + 0, wu_row[ib].d, w0, w1);
            unpack_q8_8_half(wu_row[ib].qs + a_half + 8, wu_row[ib].d, w2, w3);
            dstAu[0] = w0; dstAu[1] = w1; dstAu[2] = w2; dstAu[3] = w3;
        } else {
            dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
            dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
        }
        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
        if (b_tok < B) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(my_tok) * p.hidden + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_gu64_bn32_mma_step(sAg, sAu, sB, sg_row, has_c1, has_c2, has_c3,
                               g00, g10, g01, g11, g02, g12, g03, g13,
                               u00, u10, u01, u11, u02, u12, u03, u13);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) { moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c2) { moe_gu64_store_tile(g02, u02, sG, sU, sFlat, H_exp, 2, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g12, u12, sG, sU, sFlat, H_exp, 2, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c3) { moe_gu64_store_tile(g03, u03, sG, sU, sFlat, H_exp, 3, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g13, u13, sG, sU, sFlat, H_exp, 3, 8, B, m0, sg_row, p.ffn_dim, lane); }
}

// ============================================================================
// 7. HARDWARE simdgroup_matrix Expert-Grouped Down Projection!
//    Hybrid dispatch inside each BN=16 work item:
//    - B <= 4: Preloads ALL 4 x 512 H_exp into TG SRAM ONCE (4 KB!) -> 0 inner barriers,
//      100% coalesced 32-lane IQ4_XS half4 GEMV!
//    - B > 4: BM=64 BN=16 BK=32 MMA with preloaded super-block scales + ushort4 qs loads!
// Grid: (ceil(hidden / 64), max_tiles, 1), Threadgroup: (32, 4, 1).
// ============================================================================
inline void moe_dn64_mma_step(
    threadgroup const half* sA,
    threadgroup const half* sB,
    uint sg_row,
    bool has_c1,
    thread simdgroup_float8x8& a00, thread simdgroup_float8x8& a01,
    thread simdgroup_float8x8& a10, thread simdgroup_float8x8& a11) {
    #pragma unroll
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 mA0, mA1;
        simdgroup_load(mA0, sA + (sg_row + 0) * 40 + kk, 40);
        simdgroup_load(mA1, sA + (sg_row + 8) * 40 + kk, 40);

        simdgroup_half8x8 mB0;
        simdgroup_load(mB0, sB + 0 * 40 + kk, 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(a00, mA0, mB0, a00);
        simdgroup_multiply_accumulate(a10, mA1, mB0, a10);

        if (has_c1) {
            simdgroup_half8x8 mB1;
            simdgroup_load(mB1, sB + 8 * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a01, mA0, mB1, a01);
            simdgroup_multiply_accumulate(a11, mA1, mB1, a11);
        }
    }
}

inline void moe_dn64_store_tile(
    simdgroup_float8x8 tile,
    threadgroup float* sOut_sg,
    threadgroup const uint32_t* sFlat,
    threadgroup const float* sW,
    device float* Y_exp,
    uint c, uint r_off, uint B, uint m0, uint sg_row, uint hidden, uint lane) {
    simdgroup_store(tile, sOut_sg, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64; idx += 32) {
        uint lr = idx >> 3;
        uint lc = idx &  7;
        uint col = c * 8 + lc;
        uint out_row = m0 + sg_row + r_off + lr;
        if (col < B && out_row < hidden) {
            Y_exp[ulong(sFlat[col]) * hidden + out_row] = sOut_sg[idx] * sW[col];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void moe_grouped_down_iq4_xs(
    device const block_iq4_xs* W_down      [[buffer(0)]],
    device const float*        H_exp       [[buffer(1)]],
    device const float*        topk_weights[[buffer(2)]],
    device const uint32_t*     exp_offsets [[buffer(3)]],
    device const uint32_t*     sorted_idx  [[buffer(4)]],
    device float*              Y_exp       [[buffer(5)]],
    constant MoeBucketParams&  p           [[buffer(6)]],
    device const uint32_t*     tile_work   [[buffer(7)]],
    device const uint32_t*     tile_count  [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const uint m0     = tgid.x * 64;
    if (m0 >= p.hidden) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ffn_dim / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sA[64 * 40];  // 5.12 KB
    threadgroup half     sB[16 * 40];  // 1.28 KB
    threadgroup half     sIQ4[16];
    threadgroup uint32_t sFlat[16];
    threadgroup float    sW[16];

    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sW[tid]    = topk_weights[fi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // FAST PATH for B <= 4: preload ALL B x 512 H_exp into sA (<= 4 KB!) -> 1 barrier total, 100% coalesced!
    if (B <= 4 && p.ffn_dim == 512) {
        // 128 threads load B * 512 floats -> B * 4 floats per thread = B float4s!
        for (uint b = 0; b < B; ++b) {
            device const float4* src = reinterpret_cast<device const float4*>(H_exp + ulong(sFlat[b]) * 512);
            reinterpret_cast<threadgroup half4*>(sA + b * 512)[tid] = half4(src[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = lane >> 2;
        const uint il = lane & 3;
        const uint q_off = ib * 16 + il * 4;
        const uint lo_off = ib * 32 + il * 4;
        const uint hi_off = ib * 32 + 16 + il * 4;

        const float w0 = sW[0];
        const float w1 = (B > 1) ? sW[1] : 0.0f;
        const float w2 = (B > 2) ? sW[2] : 0.0f;
        const float w3 = (B > 3) ? sW[3] : 0.0f;

        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.hidden) break;
            device const block_iq4_xs* wd = W_down + ulong(e) * p.hidden * 2 + ulong(row) * 2;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            #pragma unroll
            for (uint sb = 0; sb < 2; ++sb) {
                device const block_iq4_xs* blk = wd + sb;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = float(blk->d) * float(ls - 32);
                const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                half4 w_lo = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                half4 w_hi = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                const uint bx = sb * 256;
                a0 = fma(dl, float(dot(w_lo, *reinterpret_cast<threadgroup const half4*>(sA + 0*512 + bx + lo_off))
                                 + dot(w_hi, *reinterpret_cast<threadgroup const half4*>(sA + 0*512 + bx + hi_off))), a0);
                if (B > 1) a1 = fma(dl, float(dot(w_lo, *reinterpret_cast<threadgroup const half4*>(sA + 1*512 + bx + lo_off))
                                            + dot(w_hi, *reinterpret_cast<threadgroup const half4*>(sA + 1*512 + bx + hi_off))), a1);
                if (B > 2) a2 = fma(dl, float(dot(w_lo, *reinterpret_cast<threadgroup const half4*>(sA + 2*512 + bx + lo_off))
                                            + dot(w_hi, *reinterpret_cast<threadgroup const half4*>(sA + 2*512 + bx + hi_off))), a2);
                if (B > 3) a3 = fma(dl, float(dot(w_lo, *reinterpret_cast<threadgroup const half4*>(sA + 3*512 + bx + lo_off))
                                            + dot(w_hi, *reinterpret_cast<threadgroup const half4*>(sA + 3*512 + bx + hi_off))), a3);
            }
            a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(sFlat[0]) * p.hidden + row] = a0 * w0;
            if (B > 1) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(sFlat[1]) * p.hidden + row] = a1 * w1; }
            if (B > 2) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(sFlat[2]) * p.hidden + row] = a2 * w2; }
            if (B > 3) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(sFlat[3]) * p.hidden + row] = a3 * w3; }
        }
        return;
    }

    const bool has_c1 = (B > 8);
    const uint a_row  = tid >> 1;
    const uint a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.hidden);
    device const block_iq4_xs* wd_row = valid_m
        ? (W_down + ulong(e) * p.hidden * n_sblocks + ulong(gm) * n_sblocks) : W_down;

    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;
    const uint my_flat = (b_tok < B) ? sFlat[b_tok] : 0;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq4_xs* blk = wd_row + sb;
        half d = half(0.0h);
        uint sh = 0, sl = 0;
        if (valid_m) {
            d = blk->d; sh = blk->scales_h;
            device const ushort* psl = reinterpret_cast<device const ushort*>(blk->scales_l);
            sl = uint(psl[0]) | (uint(psl[1]) << 16);
        }
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dLo = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half * 8);
            threadgroup half4* dHi = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + 16 + a_half * 8);
            if (valid_m) {
                const int ls = int(((sl >> (ib * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                const half dl = d * half(ls - 32);
                const ushort4 q = *reinterpret_cast<device const ushort4*>(blk->qs + ib * 16 + a_half * 8);
                dLo[0] = half4(sIQ4[q.x & 0xFu], sIQ4[(q.x >> 8) & 0xFu], sIQ4[q.y & 0xFu], sIQ4[(q.y >> 8) & 0xFu]) * dl;
                dLo[1] = half4(sIQ4[q.z & 0xFu], sIQ4[(q.z >> 8) & 0xFu], sIQ4[q.w & 0xFu], sIQ4[(q.w >> 8) & 0xFu]) * dl;
                dHi[0] = half4(sIQ4[(q.x >> 4) & 0xFu], sIQ4[q.x >> 12], sIQ4[(q.y >> 4) & 0xFu], sIQ4[q.y >> 12]) * dl;
                dHi[1] = half4(sIQ4[(q.z >> 4) & 0xFu], sIQ4[q.z >> 12], sIQ4[(q.w >> 4) & 0xFu], sIQ4[q.w >> 12]) * dl;
            } else {
                dLo[0] = half4(0.0h); dLo[1] = half4(0.0h);
                dHi[0] = half4(0.0h); dHi[1] = half4(0.0h);
            }

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (b_tok < B) {
                dstB[0] = half4(*reinterpret_cast<device const float4*>(
                    H_exp + ulong(my_flat) * p.ffn_dim + sb * 256 + ib * 32 + b_k));
            } else {
                dstB[0] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_dn64_mma_step(sA, sB, sg_row, has_c1, a00, a01, a10, a11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    moe_dn64_store_tile(a00, sOut, sFlat, sW, Y_exp, 0, 0, B, m0, sg_row, p.hidden, lane);
    moe_dn64_store_tile(a10, sOut, sFlat, sW, Y_exp, 0, 8, B, m0, sg_row, p.hidden, lane);
    if (has_c1) {
        moe_dn64_store_tile(a01, sOut, sFlat, sW, Y_exp, 1, 0, B, m0, sg_row, p.hidden, lane);
        moe_dn64_store_tile(a11, sOut, sFlat, sW, Y_exp, 1, 8, B, m0, sg_row, p.hidden, lane);
    }
}

kernel void moe_grouped_down_q4_K(
    device const block_q4_K*  W_down       [[buffer(0)]],
    device const float*       H_exp        [[buffer(1)]],
    device const float*       topk_weights [[buffer(2)]],
    device const uint32_t*    exp_offsets  [[buffer(3)]],
    device const uint32_t*    sorted_idx   [[buffer(4)]],
    device float*             Y_exp        [[buffer(5)]],
    constant MoeBucketParams& p            [[buffer(6)]],
    device const uint32_t*    tile_work    [[buffer(7)]],
    device const uint32_t*    tile_count   [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const uint m0     = tgid.x * 64;
    if (m0 >= p.hidden) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ffn_dim / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sA[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup uint32_t sFlat[16];
    threadgroup float    sW[16];

    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sW[tid]    = topk_weights[fi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fast path for B <= 4: stage all B x 512 H_exp into sA once, uint2 coalesced qs loads!
    if (B <= 4u && p.ffn_dim == 512u) {
        for (uint b = 0; b < B; ++b) {
            device const float4* src = reinterpret_cast<device const float4*>(H_exp + ulong(sFlat[b]) * 512u);
            reinterpret_cast<threadgroup half4*>(sA + b * 512u)[tid] = half4(src[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = lane >> 2, il = lane & 3;
        const uint sh = (ib & 1u) ? 4u : 0u;
        const uint q_off = (ib >> 1) * 32u + il * 8u;
        const uint e_off = ib * 32u + il * 8u;
        const float w0 = sW[0];
        const float w1 = (B > 1u) ? sW[1] : 0.0f;
        const float w2 = (B > 2u) ? sW[2] : 0.0f;
        const float w3 = (B > 3u) ? sW[3] : 0.0f;

        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.hidden) break;
            device const block_q4_K* wd = W_down + ulong(e) * p.hidden * 2u + ulong(row) * 2u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint sb = 0; sb < 2u; ++sb) {
                device const block_q4_K* blk = wd + sb;
                uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
                const float d1 = float(blk->d) * float(sc);
                const float m1 = float(blk->dmin) * float(m);
                const uint2 q64 = *reinterpret_cast<device const uint2*>(blk->qs + q_off);
                const half4 q0 = half4((q64.x >> sh) & 0xFu, (q64.x >> (sh + 8u)) & 0xFu, (q64.x >> (sh + 16u)) & 0xFu, (q64.x >> (sh + 24u)) & 0xFu);
                const half4 q1 = half4((q64.y >> sh) & 0xFu, (q64.y >> (sh + 8u)) & 0xFu, (q64.y >> (sh + 16u)) & 0xFu, (q64.y >> (sh + 24u)) & 0xFu);
                const uint bx = sb * 256u + e_off;
                {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + bx + 4);
                    half4 xs = x0 + x1;
                    a0 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 1u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx + 4);
                    half4 xs = x0 + x1;
                    a1 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 2u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx + 4);
                    half4 xs = x0 + x1;
                    a2 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 3u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx + 4);
                    half4 xs = x0 + x1;
                    a3 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
            }
            a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(sFlat[0]) * p.hidden + row] = a0 * w0;
            if (B > 1u) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(sFlat[1]) * p.hidden + row] = a1 * w1; }
            if (B > 2u) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(sFlat[2]) * p.hidden + row] = a2 * w2; }
            if (B > 3u) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(sFlat[3]) * p.hidden + row] = a3 * w3; }
        }
        return;
    }

    const bool has_c1 = (B > 8);
    const uint a_row  = tid >> 1;
    const uint a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.hidden);
    device const block_q4_K* wd_row = valid_m
        ? (W_down + ulong(e) * p.hidden * n_sblocks + ulong(gm) * n_sblocks) : W_down;
    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;
    const uint my_flat = (b_tok < B) ? sFlat[b_tok] : 0;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* blk = wd_row + sb;
        const half d_sb = valid_m ? blk->d : half(0.0h);
        const half dm_sb = valid_m ? blk->dmin : half(0.0h);
        uint3 s3 = uint3(0u);
        if (valid_m) {
            device const uint* sp = reinterpret_cast<device const uint*>(blk->scales);
            s3 = uint3(sp[0], sp[1], sp[2]);
        }
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half * 16);
            if (valid_m) {
                uint8_t sc, m;
                get_scale_min_k4_u3(ib, s3, sc, m);
                unpack_q4_K_16_half(blk, d_sb * half(sc), dm_sb * half(m), ib, a_half, dstA);
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
                dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }

            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (b_tok < B) {
                dstB[0] = half4(*reinterpret_cast<device const float4*>(
                    H_exp + ulong(my_flat) * p.ffn_dim + sb * 256 + ib * 32 + b_k));
            } else {
                dstB[0] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_dn64_mma_step(sA, sB, sg_row, has_c1, a00, a01, a10, a11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    moe_dn64_store_tile(a00, sOut, sFlat, sW, Y_exp, 0, 0, B, m0, sg_row, p.hidden, lane);
    moe_dn64_store_tile(a10, sOut, sFlat, sW, Y_exp, 0, 8, B, m0, sg_row, p.hidden, lane);
    if (has_c1) {
        moe_dn64_store_tile(a01, sOut, sFlat, sW, Y_exp, 1, 0, B, m0, sg_row, p.hidden, lane);
        moe_dn64_store_tile(a11, sOut, sFlat, sW, Y_exp, 1, 8, B, m0, sg_row, p.hidden, lane);
    }
}

kernel void moe_grouped_down_q8_0(
    device const block_q8_0*  W_down       [[buffer(0)]],
    device const float*       H_exp        [[buffer(1)]],
    device const float*       topk_weights [[buffer(2)]],
    device const uint32_t*    exp_offsets  [[buffer(3)]],
    device const uint32_t*    sorted_idx   [[buffer(4)]],
    device float*             Y_exp        [[buffer(5)]],
    constant MoeBucketParams& p            [[buffer(6)]],
    device const uint32_t*    tile_work    [[buffer(7)]],
    device const uint32_t*    tile_count   [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;

    const uint packed = tile_work[tgid.y];
    const uint e      = packed >> 16;
    const uint base   = packed & 0xFFFFu;
    const uint end    = exp_offsets[e + 1];
    const uint B      = min(16u, end - base);
    const bool has_c1 = (B > 8);

    const uint m0 = tgid.x * 64;
    if (m0 >= p.hidden) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.ffn_dim / QK8_0;
    const uint sg_row = sgid * 16;

    const uint a_row  = tid >> 1;
    const uint a_half = (tid & 1) * 16;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.hidden);
    device const block_q8_0* wd_row = valid_m
        ? (W_down + ulong(e) * p.hidden * n_blocks + ulong(gm) * n_blocks) : W_down;

    const uint b_tok = tid >> 3;
    const uint b_k   = (tid & 7) * 4;

    threadgroup half     sA[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup uint32_t sFlat[16];
    threadgroup float    sW[16];

    if (tid < B) {
        uint fi = sorted_idx[base + tid];
        sFlat[tid] = fi;
        sW[tid]    = topk_weights[fi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint my_flat = (b_tok < B) ? sFlat[b_tok] : 0;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        if (valid_m) {
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(wd_row[ib].qs + a_half + 0, wd_row[ib].d, w0, w1);
            unpack_q8_8_half(wd_row[ib].qs + a_half + 8, wd_row[ib].d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (b_tok < B) {
            dstB[0] = half4(*reinterpret_cast<device const float4*>(
                H_exp + ulong(my_flat) * p.ffn_dim + ib * 32 + b_k));
        } else {
            dstB[0] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_dn64_mma_step(sA, sB, sg_row, has_c1, a00, a01, a10, a11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    moe_dn64_store_tile(a00, sOut, sFlat, sW, Y_exp, 0, 0, B, m0, sg_row, p.hidden, lane);
    moe_dn64_store_tile(a10, sOut, sFlat, sW, Y_exp, 0, 8, B, m0, sg_row, p.hidden, lane);
    if (has_c1) {
        moe_dn64_store_tile(a01, sOut, sFlat, sW, Y_exp, 1, 0, B, m0, sg_row, p.hidden, lane);
        moe_dn64_store_tile(a11, sOut, sFlat, sW, Y_exp, 1, 8, B, m0, sg_row, p.hidden, lane);
    }
}

// ============================================================================
// 8. Vectorized float4 Sum of 8 weighted expert outputs + gated shared expert
// Grid: (hidden / 4, n_tok, 1)
// ============================================================================
kernel void moe_reduce_8_plus_shexp(
    device const float*       Y_exp      [[buffer(0)]],
    device const float*       Y_shexp    [[buffer(1)]],
    device const float*       shexp_gate [[buffer(2)]],
    device float*             Y_out      [[buffer(3)]],
    constant MoeBucketParams& p          [[buffer(4)]],
    uint2 gid                            [[thread_position_in_grid]]) {
    const uint d4 = gid.x;
    const uint tok = gid.y;
    const uint n4 = p.hidden / 4;
    if (d4 >= n4 || tok >= p.n_tok) return;

    device const float4* ysh4 = reinterpret_cast<device const float4*>(Y_shexp + ulong(tok) * p.hidden);
    float4 sum = shexp_gate[tok] * ysh4[d4];
    const ulong base = ulong(tok) * p.top_k;
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        device const float4* ye4 = reinterpret_cast<device const float4*>(Y_exp + (base + k) * p.hidden);
        sum += ye4[d4];
    }
    reinterpret_cast<device float4*>(Y_out + ulong(tok) * p.hidden)[d4] = sum;
}

// ============================================================================
// 9. High-Intensity BM=64 BN=64 BK=32 Fused HC down_inject GEMM (Q8_0, n_tok>=64)
// ============================================================================
inline void gemm64_hc_store_tile(
    simdgroup_float8x8 t, threadgroup float* sOut,
    device float* lo_out, device float* inject_out,
    uint m0, uint n0, uint sg_row, uint sg_col, uint r, uint c,
    uint ne1, uint n_tok, uint low_rank, uint hc_cnt, float scale, uint lane, bool interior) {
    simdgroup_store(t, sOut, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = lane; idx < 64; idx += 32) {
        uint out_row = m0 + sg_row + r * 8 + (idx >> 3);
        uint out_tok = n0 + sg_col + c * 8 + (idx & 7);
        if (interior || (out_row < ne1 && out_tok < n_tok)) {
            float val = sOut[idx] * scale;
            if (out_row < low_rank) {
                lo_out[ulong(out_tok) * low_rank + out_row] = silu_f32(val);
            } else {
                inject_out[ulong(out_tok) * hc_cnt + (out_row - low_rank)] = val;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gemm_q8_0_hc_down_sg_64x64(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemmParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64, n0 = tgid.y * 64;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_blocks = p.ne0 / QK8_0;
    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 32;

    threadgroup half sA[64 * 40];
    threadgroup half sB[64 * 40];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint a_row = tid >> 1, a_half = (tid & 1) * 16;
    const uint b_tok = tid >> 1, b_k    = (tid & 1) * 16;
    const bool interior = (m0 + 64 <= p.ne1 && n0 + 64 <= p.n_tok);
    const uint gm = m0 + a_row, gn = n0 + b_tok;
    const bool valid_m = interior || (gm < p.ne1);
    const bool valid_n = interior || (gn < p.n_tok);
    device const block_q8_0* w_row = valid_m ? (W + ulong(gm) * n_blocks) : W;
    device const float* x_row = valid_n ? (X + ulong(gn) * p.ne0) : X;

    for (uint ib = 0; ib < n_blocks; ++ib) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half);
        if (valid_m) {
            half4 w0, w1, w2, w3;
            unpack_q8_8_half(w_row[ib].qs + a_half + 0, w_row[ib].d, w0, w1);
            unpack_q8_8_half(w_row[ib].qs + a_half + 8, w_row[ib].d, w2, w3);
            dstA[0] = w0; dstA[1] = w1; dstA[2] = w2; dstA[3] = w3;
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }
        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
        if (valid_n) {
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ib * 32 + b_k);
            dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]); dstB[2] = half4(xv[2]); dstB[3] = half4(xv[3]);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mA0, mA1, mA2, mA3, mB0, mB1, mB2, mB3;
            simdgroup_load(mA0, sA + (sg_row +  0) * 40 + kk, 40);
            simdgroup_load(mA1, sA + (sg_row +  8) * 40 + kk, 40);
            simdgroup_load(mA2, sA + (sg_row + 16) * 40 + kk, 40);
            simdgroup_load(mA3, sA + (sg_row + 24) * 40 + kk, 40);
            simdgroup_load(mB0, sB + (sg_col +  0) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(mB1, sB + (sg_col +  8) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(mB2, sB + (sg_col + 16) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_load(mB3, sB + (sg_col + 24) * 40 + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, mA0, mB0, a00); simdgroup_multiply_accumulate(a01, mA0, mB1, a01);
            simdgroup_multiply_accumulate(a02, mA0, mB2, a02); simdgroup_multiply_accumulate(a03, mA0, mB3, a03);
            simdgroup_multiply_accumulate(a10, mA1, mB0, a10); simdgroup_multiply_accumulate(a11, mA1, mB1, a11);
            simdgroup_multiply_accumulate(a12, mA1, mB2, a12); simdgroup_multiply_accumulate(a13, mA1, mB3, a13);
            simdgroup_multiply_accumulate(a20, mA2, mB0, a20); simdgroup_multiply_accumulate(a21, mA2, mB1, a21);
            simdgroup_multiply_accumulate(a22, mA2, mB2, a22); simdgroup_multiply_accumulate(a23, mA2, mB3, a23);
            simdgroup_multiply_accumulate(a30, mA3, mB0, a30); simdgroup_multiply_accumulate(a31, mA3, mB1, a31);
            simdgroup_multiply_accumulate(a32, mA3, mB2, a32); simdgroup_multiply_accumulate(a33, mA3, mB3, a33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    const uint hc_cnt = p.ne1 - low_rank;
    gemm64_hc_store_tile(a00, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 0, 0, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a01, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 0, 1, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a02, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 0, 2, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a03, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 0, 3, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a10, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 1, 0, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a11, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 1, 1, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a12, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 1, 2, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a13, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 1, 3, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a20, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 2, 0, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a21, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 2, 1, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a22, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 2, 2, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a23, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 2, 3, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a30, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 3, 0, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a31, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 3, 1, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a32, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 3, 2, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
    gemm64_hc_store_tile(a33, sOut, lo_out, inject_out, m0, n0, sg_row, sg_col, 3, 3, p.ne1, p.n_tok, low_rank, hc_cnt, p.scale, lane, interior);
}

// ============================================================================
// 10. Q4_K Prefill Hardware simdgroup_matrix GEMMs (blk.40 MTP prefill!)
// ============================================================================
kernel void gemm_q4_K_sg(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemmParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64, n0 = tgid.y * 32;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ne0 / QK_K;
    threadgroup half sA[64 * 40];
    threadgroup half sB[32 * 40];
    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 16;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint b_tok = tid >> 2, b_k    = (tid & 3) * 8;
    const uint gm = m0 + a_row, gn = n0 + b_tok;
    const bool valid_m = (gm < p.ne1), valid_n = (gn < p.n_tok);
    device const block_q4_K* w_row = valid_m ? (W + ulong(gm) * n_sblocks) : W;
    device const float* x_row = valid_n ? (X + ulong(gn) * p.ne0) : X;

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* blk = w_row + sb;
        const half d_sb = valid_m ? blk->d : half(0.0h);
        const half dm_sb = valid_m ? blk->dmin : half(0.0h);
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half * 16);
            if (valid_m) {
                uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
                unpack_q4_K_16_half(blk, d_sb * half(sc), dm_sb * half(m), ib, a_half, dstA);
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (valid_n) {
                device const float4* xv = reinterpret_cast<device const float4*>(x_row + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA[4], mB0, mB1;
                #pragma unroll
                for (uint r = 0; r < 4; ++r) simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
                simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint out_row = m0 + sg_row + r * 8 + (idx >> 3);
                uint out_tok = n0 + sg_col + c * 8 + (idx & 7);
                if (out_row < p.ne1 && out_tok < p.n_tok) Y[ulong(out_tok) * p.ne1 + out_row] = sOut[idx] * p.scale;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_q4_K_hc_down_sg(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemmParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 64, n0 = tgid.y * 32;
    if (m0 >= p.ne1 || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ne0 / QK_K;
    threadgroup half sA[64 * 40];
    threadgroup half sB[32 * 40];
    const uint sg_row = (sgid >> 1) * 32;
    const uint sg_col = (sgid &  1) * 16;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        acc[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint b_tok = tid >> 2, b_k    = (tid & 3) * 8;
    const uint gm = m0 + a_row, gn = n0 + b_tok;
    const bool valid_m = (gm < p.ne1), valid_n = (gn < p.n_tok);
    device const block_q4_K* w_row = valid_m ? (W + ulong(gm) * n_sblocks) : W;
    device const float* x_row = valid_n ? (X + ulong(gn) * p.ne0) : X;

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* blk = w_row + sb;
        const half d_sb = valid_m ? blk->d : half(0.0h);
        const half dm_sb = valid_m ? blk->dmin : half(0.0h);
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 40 + a_half * 16);
            if (valid_m) {
                uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
                unpack_q4_K_16_half(blk, d_sb * half(sc), dm_sb * half(m), ib, a_half, dstA);
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (valid_n) {
                device const float4* xv = reinterpret_cast<device const float4*>(x_row + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mA[4], mB0, mB1;
                #pragma unroll
                for (uint r = 0; r < 4; ++r) simdgroup_load(mA[r], sA + (sg_row + r * 8) * 40 + kk, 40);
                simdgroup_load(mB0, sB + (sg_col + 0) * 40 + kk, 40, ulong2(0, 0), true);
                simdgroup_load(mB1, sB + (sg_col + 8) * 40 + kk, 40, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], mA[r], mB0, acc[r][0]);
                    simdgroup_multiply_accumulate(acc[r][1], mA[r], mB1, acc[r][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    const uint hc_cnt = p.ne1 - low_rank;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            simdgroup_store(acc[r][c], sOut, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64; idx += 32) {
                uint out_row = m0 + sg_row + r * 8 + (idx >> 3);
                uint out_tok = n0 + sg_col + c * 8 + (idx & 7);
                if (out_row < p.ne1 && out_tok < p.n_tok) {
                    float val = sOut[idx] * p.scale;
                    if (out_row < low_rank) lo_out[ulong(out_tok) * low_rank + out_row] = silu_f32(val);
                    else inject_out[ulong(out_tok) * hc_cnt + (out_row - low_rank)] = val;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_q4_K_shexp_gu_sg(
    device const block_q4_K*  W_gate [[buffer(0)]],
    device const block_q4_K*  W_up   [[buffer(1)]],
    device const float*       X      [[buffer(2)]],
    device float*             H_out  [[buffer(3)]],
    constant MoeBucketParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  lane                       [[thread_index_in_simdgroup]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32, n0 = tgid.y * 32;
    if (m0 >= p.ffn_dim || n0 >= p.n_tok) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    threadgroup half sAg[32 * 40];
    threadgroup half sAu[32 * 40];
    threadgroup half sB[32 * 40];
    const uint sg_row = sgid * 8;

    simdgroup_float8x8 g_acc[4], u_acc[4];
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        g_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint a_row = tid >> 2;
    const uint a_qtr = tid & 3;  // 0..3 -> 8 elements each inside 32-elem sub-block
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    device const block_q4_K* wg_row = valid_m ? (W_gate + ulong(gm) * n_sblocks) : W_gate;
    device const block_q4_K* wu_row = valid_m ? (W_up   + ulong(gm) * n_sblocks) : W_up;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;
    const uint gn = n0 + b_tok;
    const bool valid_n = (gn < p.n_tok);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* bg = wg_row + sb;
        device const block_q4_K* bu = wu_row + sb;
        const half dg = valid_m ? bg->d : half(0.0h), dmg = valid_m ? bg->dmin : half(0.0h);
        const half du = valid_m ? bu->d : half(0.0h), dmu = valid_m ? bu->dmin : half(0.0h);
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_qtr * 8);
            threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_qtr * 8);
            if (valid_m) {
                const uint sh = (ib & 1u) ? 4u : 0u;
                const uint q_off = (ib >> 1) * 32u + a_qtr * 8u;
                uint8_t scg, mg, scu, mu;
                get_scale_min_k4(ib, bg->scales, scg, mg);
                get_scale_min_k4(ib, bu->scales, scu, mu);
                const half d1g = dg * half(scg), m1g = dmg * half(mg);
                const half d1u = du * half(scu), m1u = dmu * half(mu);
                const uint2 qg = *reinterpret_cast<device const uint2*>(bg->qs + q_off);
                const uint2 qu = *reinterpret_cast<device const uint2*>(bu->qs + q_off);
                dstAg[0] = fma(half4((qg.x >> sh) & 0xFu, (qg.x >> (sh + 8u)) & 0xFu, (qg.x >> (sh + 16u)) & 0xFu, (qg.x >> (sh + 24u)) & 0xFu), d1g, -m1g);
                dstAg[1] = fma(half4((qg.y >> sh) & 0xFu, (qg.y >> (sh + 8u)) & 0xFu, (qg.y >> (sh + 16u)) & 0xFu, (qg.y >> (sh + 24u)) & 0xFu), d1g, -m1g);
                dstAu[0] = fma(half4((qu.x >> sh) & 0xFu, (qu.x >> (sh + 8u)) & 0xFu, (qu.x >> (sh + 16u)) & 0xFu, (qu.x >> (sh + 24u)) & 0xFu), d1u, -m1u);
                dstAu[1] = fma(half4((qu.y >> sh) & 0xFu, (qu.y >> (sh + 8u)) & 0xFu, (qu.y >> (sh + 16u)) & 0xFu, (qu.y >> (sh + 24u)) & 0xFu), d1u, -m1u);
            } else {
                dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h);
                dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (valid_n) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(gn) * p.hidden + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mAg, mAu;
                simdgroup_load(mAg, sAg + sg_row * 40 + kk, 40);
                simdgroup_load(mAu, sAu + sg_row * 40 + kk, 40);
                #pragma unroll
                for (uint c = 0; c < 4; ++c) {
                    simdgroup_half8x8 mB;
                    simdgroup_load(mB, sB + (c * 8) * 40 + kk, 40, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(g_acc[c], mAg, mB, g_acc[c]);
                    simdgroup_multiply_accumulate(u_acc[c], mAu, mB, u_acc[c]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        simdgroup_store(g_acc[c], sG, 8);
        simdgroup_store(u_acc[c], sU, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64; idx += 32) {
            uint out_row = m0 + sg_row + (idx >> 3);
            uint out_tok = n0 + c * 8 + (idx & 7);
            if (out_row < p.ffn_dim && out_tok < p.n_tok) {
                H_out[ulong(out_tok) * p.ffn_dim + out_row] = silu_f32(sG[idx]) * sU[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_grouped_gu_q4_K(
    device const block_q4_K*  W_gate      [[buffer(0)]],
    device const block_q4_K*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(16u, exp_offsets[e + 1] - base);
    const bool has_c1 = (B > 8);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_q4_K* wg_row = W_gate + row_off;
    device const block_q4_K* wu_row = W_up   + row_off;
    const uint b_tok = tid >> 3, b_k = (tid & 7) * 4;

    threadgroup half     sAg[64 * 40];
    threadgroup half     sAu[64 * 40];
    threadgroup half     sB[16 * 40];
    threadgroup uint32_t sFlat[16];
    threadgroup uint32_t sTok[16];
    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sTok[tid] = fi / p.top_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* bg = wg_row + sb;
        device const block_q4_K* bu = wu_row + sb;
        const half dg = valid_m ? bg->d : half(0.0h), dmg = valid_m ? bg->dmin : half(0.0h);
        const half du = valid_m ? bu->d : half(0.0h), dmu = valid_m ? bu->dmin : half(0.0h);
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 40 + a_half * 16);
            threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 40 + a_half * 16);
            if (valid_m) {
                uint8_t scg, mg, scu, mu;
                get_scale_min_k4(ib, bg->scales, scg, mg);
                get_scale_min_k4(ib, bu->scales, scu, mu);
                unpack_q4_K_16_half(bg, dg * half(scg), dmg * half(mg), ib, a_half, dstAg);
                unpack_q4_K_16_half(bu, du * half(scu), dmu * half(mu), ib, a_half, dstAu);
            } else {
                dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
                dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 40 + b_k);
            if (b_tok < B) {
                dstB[0] = half4(*reinterpret_cast<device const float4*>(X + ulong(my_tok) * p.hidden + sb * 256u + ib * 32u + b_k));
            } else {
                dstB[0] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_mma_step(sAg, sAu, sB, sg_row, has_c1, g00, g01, g10, g11, u00, u01, u10, u11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) {
        moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane);
        moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane);
    }
}

kernel void moe_grouped_gu_bn32_q4_K(
    device const block_q4_K*  W_gate      [[buffer(0)]],
    device const block_q4_K*  W_up        [[buffer(1)]],
    device const float*       X           [[buffer(2)]],
    device const uint32_t*    exp_offsets [[buffer(3)]],
    device const uint32_t*    sorted_idx  [[buffer(4)]],
    device float*             H_exp       [[buffer(5)]],
    constant MoeBucketParams& p           [[buffer(6)]],
    device const uint32_t*    tile_work   [[buffer(7)]],
    device const uint32_t*    tile_count  [[buffer(8)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint  lane                            [[thread_index_in_simdgroup]],
    uint  sgid                            [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.ffn_dim) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.hidden / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sAg[64 * 36];
    threadgroup half     sAu[64 * 36];
    threadgroup half     sB[32 * 36];
    threadgroup uint32_t sFlat[32];
    threadgroup uint32_t sTok[32];
    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sTok[tid] = fi / p.top_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (B <= 4u && p.hidden == 2048u) {
        const uint ib = lane >> 2, il = lane & 3;
        const uint sh = (ib & 1u) ? 4u : 0u;
        const uint q_off = (ib >> 1) * 32u + il * 8u;
        const uint e_off = ib * 32u + il * 8u;
        const uint t0 = sTok[0];
        const uint t1 = (B > 1u) ? sTok[1] : t0;
        const uint t2 = (B > 2u) ? sTok[2] : t0;
        const uint t3 = (B > 3u) ? sTok[3] : t0;
        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.ffn_dim) break;
            const ulong ro = ulong(e) * p.ffn_dim * 8u + ulong(row) * 8u;
            device const block_q4_K* wg = W_gate + ro;
            device const block_q4_K* wu = W_up   + ro;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (uint sb = 0; sb < 8u; ++sb) {
                const uint xo = sb * 256u + e_off;
                uint8_t scg, mg, scu, mu;
                get_scale_min_k4(ib, wg[sb].scales, scg, mg);
                get_scale_min_k4(ib, wu[sb].scales, scu, mu);
                const float dg = float(wg[sb].d) * float(scg), dmg = float(wg[sb].dmin) * float(mg);
                const float du = float(wu[sb].d) * float(scu), dmu = float(wu[sb].dmin) * float(mu);
                const uint2 qg = *reinterpret_cast<device const uint2*>(wg[sb].qs + q_off);
                const uint2 qu = *reinterpret_cast<device const uint2*>(wu[sb].qs + q_off);
                const half4 gq0 = half4((qg.x >> sh) & 0xFu, (qg.x >> (sh + 8u)) & 0xFu, (qg.x >> (sh + 16u)) & 0xFu, (qg.x >> (sh + 24u)) & 0xFu);
                const half4 gq1 = half4((qg.y >> sh) & 0xFu, (qg.y >> (sh + 8u)) & 0xFu, (qg.y >> (sh + 16u)) & 0xFu, (qg.y >> (sh + 24u)) & 0xFu);
                const half4 uq0 = half4((qu.x >> sh) & 0xFu, (qu.x >> (sh + 8u)) & 0xFu, (qu.x >> (sh + 16u)) & 0xFu, (qu.x >> (sh + 24u)) & 0xFu);
                const half4 uq1 = half4((qu.y >> sh) & 0xFu, (qu.y >> (sh + 8u)) & 0xFu, (qu.y >> (sh + 16u)) & 0xFu, (qu.y >> (sh + 24u)) & 0xFu);
                {
                    device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t0) * 2048u + xo);
                    const half4 x0 = half4(xv[0]), x1 = half4(xv[1]); const float4 xs = xv[0] + xv[1]; const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g0 += fma(dg, float(dot(gq0, x0) + dot(gq1, x1)), -dmg * sx);
                    u0 += fma(du, float(dot(uq0, x0) + dot(uq1, x1)), -dmu * sx);
                }
                if (B > 1u) {
                    device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t1) * 2048u + xo);
                    const half4 x0 = half4(xv[0]), x1 = half4(xv[1]); const float4 xs = xv[0] + xv[1]; const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g1 += fma(dg, float(dot(gq0, x0) + dot(gq1, x1)), -dmg * sx);
                    u1 += fma(du, float(dot(uq0, x0) + dot(uq1, x1)), -dmu * sx);
                }
                if (B > 2u) {
                    device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t2) * 2048u + xo);
                    const half4 x0 = half4(xv[0]), x1 = half4(xv[1]); const float4 xs = xv[0] + xv[1]; const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g2 += fma(dg, float(dot(gq0, x0) + dot(gq1, x1)), -dmg * sx);
                    u2 += fma(du, float(dot(uq0, x0) + dot(uq1, x1)), -dmu * sx);
                }
                if (B > 3u) {
                    device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(t3) * 2048u + xo);
                    const half4 x0 = half4(xv[0]), x1 = half4(xv[1]); const float4 xs = xv[0] + xv[1]; const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                    g3 += fma(dg, float(dot(gq0, x0) + dot(gq1, x1)), -dmg * sx);
                    u3 += fma(du, float(dot(uq0, x0) + dot(uq1, x1)), -dmu * sx);
                }
            }
            g0 = simd_sum(g0); u0 = simd_sum(u0); if (lane == 0) H_exp[ulong(sFlat[0]) * p.ffn_dim + row] = silu_f32(g0) * u0;
            if (B > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0) H_exp[ulong(sFlat[1]) * p.ffn_dim + row] = silu_f32(g1) * u1; }
            if (B > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0) H_exp[ulong(sFlat[2]) * p.ffn_dim + row] = silu_f32(g2) * u2; }
            if (B > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0) H_exp[ulong(sFlat[3]) * p.ffn_dim + row] = silu_f32(g3) * u3; }
        }
        return;
    }

    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.ffn_dim);
    const ulong exp_row_off = valid_m ? (ulong(e) * p.ffn_dim * n_sblocks + ulong(gm) * n_sblocks) : 0;
    device const block_q4_K* wg_row = W_gate + exp_row_off;
    device const block_q4_K* wu_row = W_up   + exp_row_off;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;
    const uint my_tok = (b_tok < B) ? sTok[b_tok] : 0;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), g13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), u13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* bg = wg_row + sb;
        device const block_q4_K* bu = wu_row + sb;
        const half dg = valid_m ? bg->d : half(0.0h), dmg = valid_m ? bg->dmin : half(0.0h);
        const half du = valid_m ? bu->d : half(0.0h), dmu = valid_m ? bu->dmin : half(0.0h);
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstAg = reinterpret_cast<threadgroup half4*>(sAg + a_row * 36 + a_half * 16);
            threadgroup half4* dstAu = reinterpret_cast<threadgroup half4*>(sAu + a_row * 36 + a_half * 16);
            if (valid_m) {
                uint8_t scg, mg, scu, mu;
                get_scale_min_k4(ib, bg->scales, scg, mg);
                get_scale_min_k4(ib, bu->scales, scu, mu);
                unpack_q4_K_16_half(bg, dg * half(scg), dmg * half(mg), ib, a_half, dstAg);
                unpack_q4_K_16_half(bu, du * half(scu), dmu * half(mu), ib, a_half, dstAu);
            } else {
                dstAg[0] = half4(0.0h); dstAg[1] = half4(0.0h); dstAg[2] = half4(0.0h); dstAg[3] = half4(0.0h);
                dstAu[0] = half4(0.0h); dstAu[1] = half4(0.0h); dstAu[2] = half4(0.0h); dstAu[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
            if (b_tok < B) {
                device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(my_tok) * p.hidden + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_gu64_bn32_mma_step(sAg, sAu, sB, sg_row, has_c1, has_c2, has_c3,
                                   g00, g10, g01, g11, g02, g12, g03, g13,
                                   u00, u10, u01, u11, u02, u12, u03, u13);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sG = reinterpret_cast<threadgroup float*>(sAg) + sgid * 64;
    threadgroup float* sU = reinterpret_cast<threadgroup float*>(sAu) + sgid * 64;
    moe_gu64_store_tile(g00, u00, sG, sU, sFlat, H_exp, 0, 0, B, m0, sg_row, p.ffn_dim, lane);
    moe_gu64_store_tile(g10, u10, sG, sU, sFlat, H_exp, 0, 8, B, m0, sg_row, p.ffn_dim, lane);
    if (has_c1) { moe_gu64_store_tile(g01, u01, sG, sU, sFlat, H_exp, 1, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g11, u11, sG, sU, sFlat, H_exp, 1, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c2) { moe_gu64_store_tile(g02, u02, sG, sU, sFlat, H_exp, 2, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g12, u12, sG, sU, sFlat, H_exp, 2, 8, B, m0, sg_row, p.ffn_dim, lane); }
    if (has_c3) { moe_gu64_store_tile(g03, u03, sG, sU, sFlat, H_exp, 3, 0, B, m0, sg_row, p.ffn_dim, lane); moe_gu64_store_tile(g13, u13, sG, sU, sFlat, H_exp, 3, 8, B, m0, sg_row, p.ffn_dim, lane); }
}

// ============================================================================
// 11. BN=32 Expert-Grouped Down Projections (Q4_K & IQ4_XS)!
//     Cuts MoE down weight dequantization & DRAM reads in HALF on all experts
//     with > 16 tokens! Only 6.9 KB TG SRAM -> 4 TGs/core on Apple M1 Pro!
// ============================================================================
inline void moe_dn64_bn32_mma_step(
    threadgroup const half* sA,
    threadgroup const half* sB,
    uint sg_row, bool has_c1, bool has_c2, bool has_c3,
    thread simdgroup_float8x8& a00, thread simdgroup_float8x8& a10,
    thread simdgroup_float8x8& a01, thread simdgroup_float8x8& a11,
    thread simdgroup_float8x8& a02, thread simdgroup_float8x8& a12,
    thread simdgroup_float8x8& a03, thread simdgroup_float8x8& a13) {
    #pragma unroll
    for (uint kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 mA0, mA1, mB;
        simdgroup_load(mA0, sA + (sg_row + 0) * 36 + kk, 36);
        simdgroup_load(mA1, sA + (sg_row + 8) * 36 + kk, 36);

        simdgroup_load(mB, sB + 0 * 36 + kk, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(a00, mA0, mB, a00);
        simdgroup_multiply_accumulate(a10, mA1, mB, a10);
        if (has_c1) {
            simdgroup_load(mB, sB + 8 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a01, mA0, mB, a01);
            simdgroup_multiply_accumulate(a11, mA1, mB, a11);
        }
        if (has_c2) {
            simdgroup_load(mB, sB + 16 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a02, mA0, mB, a02);
            simdgroup_multiply_accumulate(a12, mA1, mB, a12);
        }
        if (has_c3) {
            simdgroup_load(mB, sB + 24 * 36 + kk, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a03, mA0, mB, a03);
            simdgroup_multiply_accumulate(a13, mA1, mB, a13);
        }
    }
}

kernel void moe_grouped_down_bn32_q4_K(
    device const block_q4_K*  W_down       [[buffer(0)]],
    device const float*       H_exp        [[buffer(1)]],
    device const float*       topk_weights [[buffer(2)]],
    device const uint32_t*    exp_offsets  [[buffer(3)]],
    device const uint32_t*    sorted_idx   [[buffer(4)]],
    device float*             Y_exp        [[buffer(5)]],
    constant MoeBucketParams& p            [[buffer(6)]],
    device const uint32_t*    tile_work    [[buffer(7)]],
    device const uint32_t*    tile_count   [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.hidden) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ffn_dim / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sA[64 * 36];  // 4,608 B
    threadgroup half     sB[32 * 36];  // 2,304 B
    threadgroup uint32_t sFlat[32];
    threadgroup float    sW[32];
    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sW[tid] = topk_weights[fi]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (B <= 4u && p.ffn_dim == 512u) {
        for (uint b = 0; b < B; ++b) {
            device const float4* src = reinterpret_cast<device const float4*>(H_exp + ulong(sFlat[b]) * 512u);
            reinterpret_cast<threadgroup half4*>(sA + b * 512u)[tid] = half4(src[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ib = lane >> 2, il = lane & 3;
        const uint sh = (ib & 1u) ? 4u : 0u;
        const uint q_off = (ib >> 1) * 32u + il * 8u;
        const uint e_off = ib * 32u + il * 8u;
        const float w0 = sW[0];
        const float w1 = (B > 1u) ? sW[1] : 0.0f;
        const float w2 = (B > 2u) ? sW[2] : 0.0f;
        const float w3 = (B > 3u) ? sW[3] : 0.0f;

        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.hidden) break;
            device const block_q4_K* wd = W_down + ulong(e) * p.hidden * 2u + ulong(row) * 2u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint sb = 0; sb < 2u; ++sb) {
                device const block_q4_K* blk = wd + sb;
                uint8_t sc, m; get_scale_min_k4(ib, blk->scales, sc, m);
                const float d1 = float(blk->d) * float(sc);
                const float m1 = float(blk->dmin) * float(m);
                const uint2 q64 = *reinterpret_cast<device const uint2*>(blk->qs + q_off);
                const half4 q0 = half4((q64.x >> sh) & 0xFu, (q64.x >> (sh + 8u)) & 0xFu, (q64.x >> (sh + 16u)) & 0xFu, (q64.x >> (sh + 24u)) & 0xFu);
                const half4 q1 = half4((q64.y >> sh) & 0xFu, (q64.y >> (sh + 8u)) & 0xFu, (q64.y >> (sh + 16u)) & 0xFu, (q64.y >> (sh + 24u)) & 0xFu);
                const uint bx = sb * 256u + e_off;
                {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + bx + 4);
                    half4 xs = x0 + x1;
                    a0 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 1u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx + 4);
                    half4 xs = x0 + x1;
                    a1 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 2u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx + 4);
                    half4 xs = x0 + x1;
                    a2 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
                if (B > 3u) {
                    half4 x0 = *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx);
                    half4 x1 = *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx + 4);
                    half4 xs = x0 + x1;
                    a3 += fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * (float(xs.x + xs.y) + float(xs.z + xs.w)));
                }
            }
            a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(sFlat[0]) * p.hidden + row] = a0 * w0;
            if (B > 1u) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(sFlat[1]) * p.hidden + row] = a1 * w1; }
            if (B > 2u) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(sFlat[2]) * p.hidden + row] = a2 * w2; }
            if (B > 3u) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(sFlat[3]) * p.hidden + row] = a3 * w3; }
        }
        return;
    }

    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.hidden);
    device const block_q4_K* wd_row = valid_m
        ? (W_down + ulong(e) * p.hidden * n_sblocks + ulong(gm) * n_sblocks) : W_down;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;
    const uint my_flat = (b_tok < B) ? sFlat[b_tok] : 0;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_q4_K* blk = wd_row + sb;
        const half d_sb = valid_m ? blk->d : half(0.0h);
        const half dm_sb = valid_m ? blk->dmin : half(0.0h);
        uint3 s3 = uint3(0u);
        if (valid_m) {
            device const uint* sp = reinterpret_cast<device const uint*>(blk->scales);
            s3 = uint3(sp[0], sp[1], sp[2]);
        }
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(sA + a_row * 36 + a_half * 16);
            if (valid_m) {
                uint8_t sc, m; get_scale_min_k4_u3(ib, s3, sc, m);
                unpack_q4_K_16_half(blk, d_sb * half(sc), dm_sb * half(m), ib, a_half, dstA);
            } else {
                dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
            if (b_tok < B) {
                device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(my_flat) * p.ffn_dim + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_dn64_bn32_mma_step(sA, sB, sg_row, has_c1, has_c2, has_c3,
                                   a00, a10, a01, a11, a02, a12, a03, a13);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    moe_dn64_store_tile(a00, sOut, sFlat, sW, Y_exp, 0, 0, B, m0, sg_row, p.hidden, lane);
    moe_dn64_store_tile(a10, sOut, sFlat, sW, Y_exp, 0, 8, B, m0, sg_row, p.hidden, lane);
    if (has_c1) { moe_dn64_store_tile(a01, sOut, sFlat, sW, Y_exp, 1, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a11, sOut, sFlat, sW, Y_exp, 1, 8, B, m0, sg_row, p.hidden, lane); }
    if (has_c2) { moe_dn64_store_tile(a02, sOut, sFlat, sW, Y_exp, 2, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a12, sOut, sFlat, sW, Y_exp, 2, 8, B, m0, sg_row, p.hidden, lane); }
    if (has_c3) { moe_dn64_store_tile(a03, sOut, sFlat, sW, Y_exp, 3, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a13, sOut, sFlat, sW, Y_exp, 3, 8, B, m0, sg_row, p.hidden, lane); }
}

kernel void moe_grouped_down_bn32_iq4_xs(
    device const block_iq4_xs* W_down      [[buffer(0)]],
    device const float*        H_exp       [[buffer(1)]],
    device const float*        topk_weights[[buffer(2)]],
    device const uint32_t*     exp_offsets [[buffer(3)]],
    device const uint32_t*     sorted_idx  [[buffer(4)]],
    device float*              Y_exp       [[buffer(5)]],
    constant MoeBucketParams&  p           [[buffer(6)]],
    device const uint32_t*     tile_work   [[buffer(7)]],
    device const uint32_t*     tile_count  [[buffer(8)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint  lane                             [[thread_index_in_simdgroup]],
    uint  sgid                             [[simdgroup_index_in_threadgroup]]) {
    if (tgid.y >= tile_count[0]) return;
    const uint packed = tile_work[tgid.y];
    const uint e = packed >> 16, base = packed & 0xFFFFu;
    const uint B = min(32u, exp_offsets[e + 1] - base);
    const uint m0 = tgid.x * 64;
    if (m0 >= p.hidden) return;

    const uint tid = sgid * 32 + lane;
    const uint n_sblocks = p.ffn_dim / QK_K;
    const uint sg_row = sgid * 16;

    threadgroup half     sA[64 * 36];
    threadgroup half     sB[32 * 36];
    threadgroup half     sIQ4[16];
    threadgroup uint32_t sFlat[32];
    threadgroup float    sW[32];
    if (tid < 16) sIQ4[tid] = half(kValuesIQ4NL[tid]);
    if (tid < B) { uint fi = sorted_idx[base + tid]; sFlat[tid] = fi; sW[tid] = topk_weights[fi]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (B <= 4u && p.ffn_dim == 512u) {
        for (uint b = 0; b < B; ++b) {
            device const float4* src = reinterpret_cast<device const float4*>(H_exp + ulong(sFlat[b]) * 512u);
            reinterpret_cast<threadgroup half4*>(sA + b * 512u)[tid] = half4(src[tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ib = lane >> 2, il = lane & 3;
        const uint q_off = ib * 16u + il * 4u;
        const uint lo_off = ib * 32u + il * 4u, hi_off = ib * 32u + 16u + il * 4u;
        const float w0 = sW[0], w1 = (B > 1u) ? sW[1] : 0.0f, w2 = (B > 2u) ? sW[2] : 0.0f, w3 = (B > 3u) ? sW[3] : 0.0f;
        for (uint r = 0; r < 16; ++r) {
            const uint row = m0 + sg_row + r;
            if (row >= p.hidden) break;
            device const block_iq4_xs* wd = W_down + ulong(e) * p.hidden * 2u + ulong(row) * 2u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint sb = 0; sb < 2u; ++sb) {
                device const block_iq4_xs* blk = wd + sb;
                const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk->scales_h >> (2 * ib)) & 3) << 4);
                const float dl = float(blk->d) * float(ls - 32);
                const ushort2 q2 = *reinterpret_cast<device const ushort2*>(blk->qs + q_off);
                half4 wl = half4(sIQ4[q2.x & 0xFu], sIQ4[(q2.x >> 8) & 0xFu], sIQ4[q2.y & 0xFu], sIQ4[(q2.y >> 8) & 0xFu]);
                half4 wh = half4(sIQ4[(q2.x >> 4) & 0xFu], sIQ4[q2.x >> 12], sIQ4[(q2.y >> 4) & 0xFu], sIQ4[q2.y >> 12]);
                const uint bx = sb * 256u;
                a0 = fma(dl, float(dot(wl, *reinterpret_cast<threadgroup const half4*>(sA + bx + lo_off)) + dot(wh, *reinterpret_cast<threadgroup const half4*>(sA + bx + hi_off))), a0);
                if (B > 1u) a1 = fma(dl, float(dot(wl, *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx + lo_off)) + dot(wh, *reinterpret_cast<threadgroup const half4*>(sA + 512u + bx + hi_off))), a1);
                if (B > 2u) a2 = fma(dl, float(dot(wl, *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx + lo_off)) + dot(wh, *reinterpret_cast<threadgroup const half4*>(sA + 1024u + bx + hi_off))), a2);
                if (B > 3u) a3 = fma(dl, float(dot(wl, *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx + lo_off)) + dot(wh, *reinterpret_cast<threadgroup const half4*>(sA + 1536u + bx + hi_off))), a3);
            }
            a0 = simd_sum(a0); if (lane == 0) Y_exp[ulong(sFlat[0]) * p.hidden + row] = a0 * w0;
            if (B > 1u) { a1 = simd_sum(a1); if (lane == 0) Y_exp[ulong(sFlat[1]) * p.hidden + row] = a1 * w1; }
            if (B > 2u) { a2 = simd_sum(a2); if (lane == 0) Y_exp[ulong(sFlat[2]) * p.hidden + row] = a2 * w2; }
            if (B > 3u) { a3 = simd_sum(a3); if (lane == 0) Y_exp[ulong(sFlat[3]) * p.hidden + row] = a3 * w3; }
        }
        return;
    }

    const bool has_c1 = (B > 8), has_c2 = (B > 16), has_c3 = (B > 24);
    const uint a_row = tid >> 1, a_half = tid & 1;
    const uint gm = m0 + a_row;
    const bool valid_m = (gm < p.hidden);
    device const block_iq4_xs* wd_row = valid_m
        ? (W_down + ulong(e) * p.hidden * n_sblocks + ulong(gm) * n_sblocks) : W_down;
    const uint b_tok = tid >> 2, b_k = (tid & 3) * 8;
    const uint my_flat = (b_tok < B) ? sFlat[b_tok] : 0;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0; sb < n_sblocks; ++sb) {
        device const block_iq4_xs* blk = wd_row + sb;
        half d = 0.0h; uint sh = 0, sl = 0;
        if (valid_m) {
            d = blk->d; sh = blk->scales_h;
            device const ushort* psl = reinterpret_cast<device const ushort*>(blk->scales_l);
            sl = uint(psl[0]) | (uint(psl[1]) << 16);
        }
        #pragma unroll
        for (uint ib = 0; ib < 8; ++ib) {
            threadgroup half4* dLo = reinterpret_cast<threadgroup half4*>(sA + a_row * 36 + a_half * 8);
            threadgroup half4* dHi = reinterpret_cast<threadgroup half4*>(sA + a_row * 36 + 16 + a_half * 8);
            if (valid_m) {
                const int ls = int(((sl >> (ib * 4)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                const half dl = d * half(ls - 32);
                const ushort4 q = *reinterpret_cast<device const ushort4*>(blk->qs + ib * 16 + a_half * 8);
                dLo[0] = half4(sIQ4[q.x & 0xFu], sIQ4[(q.x >> 8) & 0xFu], sIQ4[q.y & 0xFu], sIQ4[(q.y >> 8) & 0xFu]) * dl;
                dLo[1] = half4(sIQ4[q.z & 0xFu], sIQ4[(q.z >> 8) & 0xFu], sIQ4[q.w & 0xFu], sIQ4[(q.w >> 8) & 0xFu]) * dl;
                dHi[0] = half4(sIQ4[(q.x >> 4) & 0xFu], sIQ4[q.x >> 12], sIQ4[(q.y >> 4) & 0xFu], sIQ4[q.y >> 12]) * dl;
                dHi[1] = half4(sIQ4[(q.z >> 4) & 0xFu], sIQ4[q.z >> 12], sIQ4[(q.w >> 4) & 0xFu], sIQ4[q.w >> 12]) * dl;
            } else {
                dLo[0] = half4(0.0h); dLo[1] = half4(0.0h); dHi[0] = half4(0.0h); dHi[1] = half4(0.0h);
            }
            threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(sB + b_tok * 36 + b_k);
            if (b_tok < B) {
                device const float4* xv = reinterpret_cast<device const float4*>(H_exp + ulong(my_flat) * p.ffn_dim + sb * 256u + ib * 32u + b_k);
                dstB[0] = half4(xv[0]); dstB[1] = half4(xv[1]);
            } else {
                dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            moe_dn64_bn32_mma_step(sA, sB, sg_row, has_c1, has_c2, has_c3,
                                   a00, a10, a01, a11, a02, a12, a03, a13);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sOut = reinterpret_cast<threadgroup float*>(sA) + sgid * 64;
    moe_dn64_store_tile(a00, sOut, sFlat, sW, Y_exp, 0, 0, B, m0, sg_row, p.hidden, lane);
    moe_dn64_store_tile(a10, sOut, sFlat, sW, Y_exp, 0, 8, B, m0, sg_row, p.hidden, lane);
    if (has_c1) { moe_dn64_store_tile(a01, sOut, sFlat, sW, Y_exp, 1, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a11, sOut, sFlat, sW, Y_exp, 1, 8, B, m0, sg_row, p.hidden, lane); }
    if (has_c2) { moe_dn64_store_tile(a02, sOut, sFlat, sW, Y_exp, 2, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a12, sOut, sFlat, sW, Y_exp, 2, 8, B, m0, sg_row, p.hidden, lane); }
    if (has_c3) { moe_dn64_store_tile(a03, sOut, sFlat, sW, Y_exp, 3, 0, B, m0, sg_row, p.hidden, lane); moe_dn64_store_tile(a13, sOut, sFlat, sW, Y_exp, 3, 8, B, m0, sg_row, p.hidden, lane); }
}
