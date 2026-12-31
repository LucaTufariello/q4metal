#include "common.metal"

struct GemvParams {
    uint ne0;     // input dim (columns of W)
    uint ne1;     // output dim (rows of W)
    uint n_tok;   // total tokens in batch
    float scale;  // optional post-scale (1.0f normally, 0.25f for HC down_inject)
};

// ============================================================================
// Apple M1 Pro Specialized Ultra-Low-Register Q8_0 GEMV Kernels!
// Separate B=1 and B=2 functions prevent Metal/LLVM from inflating register
// allocation to the worst-case B=4 branch, maintaining full Apple7 occupancy!
// ============================================================================

inline void store_hc_down_val(uint row, uint tok, float val, uint low_rank, uint hc_cnt,
                              device float* lo_out, device float* inject_out) {
    if (row < low_rank) {
        lo_out[ulong(tok) * low_rank + row] = silu_f32(val);
    } else {
        inject_out[ulong(tok) * hc_cnt + (row - low_rank)] = val;
    }
}

// B=1 specialized Q8_0 GEMV (2 rows/SG, half4 dot -> 190.7 GB/s on M1 Pro!)
// Grid: (ceil(ne1 / 8), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q8_0_r2_b1(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;

    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    device const block_q8_0* w0_row = W + ulong(row0) * n_blocks;
    device const block_q8_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : w0_row;

    const uint blk0 = lane >> 2;
    const uint sub  = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        device const float4* xv = reinterpret_cast<device const float4*>(X + ib * 32 + sub);
        half4 x0 = half4(xv[0]);
        half4 x1 = half4(xv[1]);

        device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + sub);
        ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
        half4 w0a = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w0b = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        a0 = fma(float(w0_row[ib].d), float(dot(w0a, x0) + dot(w0b, x1)), a0);

        if (has_r1) {
            device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + sub);
            ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
            half4 w1a = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8));
            half4 w1b = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8));
            a1 = fma(float(w1_row[ib].d), float(dot(w1a, x0) + dot(w1b, x1)), a1);
        }
    }
    a0 = simd_sum(a0);
    if (has_r1) a1 = simd_sum(a1);
    if (lane == 0) {
        Y[row0] = a0 * p.scale;
        if (has_r1) Y[row0 + 1] = a1 * p.scale;
    }
}

// B=2 specialized Q8_0 GEMV for MTP=1 verify (2 rows/SG + threadgroup sX[2*256] -> 186 GB/s!)
// Grid: (ceil(ne1 / 8), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q8_0_r2_b2(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    device const block_q8_0* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q8_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;

    const uint blk0 = lane >> 2;
    const uint sub  = (lane & 3) * 8;
    const uint tid  = sgid * 32 + lane;

    threadgroup half sX[2 * 256];
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    const uint lt = tid >> 6;        // 0 or 1 (64 threads/tok -> 4 floats/thread)
    const uint li = (tid & 63) * 4;  // 0..252
    for (uint ib0 = 0; ib0 < n_blocks; ib0 += 8) {
        *reinterpret_cast<threadgroup half4*>(sX + lt * 256 + li) =
            half4(*reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + ib0 * 32 + li));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint ib = ib0 + blk0;
            const uint sxo = blk0 * 32 + sub;
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo + 4);

            const float d0 = float(w0_row[ib].d);
            device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + sub);
            ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
            half4 w0a = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w0b = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            a00 = fma(d0, float(dot(w0a, x0a) + dot(w0b, x0b)), a00);
            a01 = fma(d0, float(dot(w0a, x1a) + dot(w0b, x1b)), a01);

            if (has_r1) {
                const float d1 = float(w1_row[ib].d);
                device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + sub);
                ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
                half4 w1a = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8));
                half4 w1b = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8));
                a10 = fma(d1, float(dot(w1a, x0a) + dot(w1b, x0b)), a10);
                a11 = fma(d1, float(dot(w1a, x1a) + dot(w1b, x1b)), a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        if (lane == 0) {
            Y[row0] = a00 * p.scale;
            Y[ulong(p.ne1) + row0] = a01 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale;
            Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
        }
    }
}

// B=3 specialized Q8_0 GEMV for MTP=2 verify (2 rows/SG + threadgroup sX[3*256] -> ~140 GB/s, 2x faster!)
// Grid: (ceil(ne1 / 8), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q8_0_r2_b3(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    device const block_q8_0* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q8_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;

    const uint blk0 = lane >> 2;
    const uint sub  = (lane & 3) * 8;
    const uint tid  = sgid * 32 + lane;

    threadgroup half sX[3 * 256];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;

    const uint lt = tid >> 5;        // 0..3
    const uint li = (tid & 31) * 8;  // 0..248
    for (uint ib0 = 0; ib0 < n_blocks; ib0 += 8) {
        if (lt < 3) {
            threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256 + li);
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + ib0 * 32 + li);
            dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint ib = ib0 + blk0;
            const uint sxo = blk0 * 32 + sub;
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + 0 * 256 + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + 0 * 256 + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 1 * 256 + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 1 * 256 + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 2 * 256 + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 2 * 256 + sxo + 4);

            const float d0 = float(w0_row[ib].d);
            device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + sub);
            ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
            half4 w0a = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w0b = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            a00 = fma(d0, float(dot(w0a, x0a) + dot(w0b, x0b)), a00);
            a01 = fma(d0, float(dot(w0a, x1a) + dot(w0b, x1b)), a01);
            a02 = fma(d0, float(dot(w0a, x2a) + dot(w0b, x2b)), a02);

            if (has_r1) {
                const float d1 = float(w1_row[ib].d);
                device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + sub);
                ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
                half4 w1a = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8));
                half4 w1b = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8));
                a10 = fma(d1, float(dot(w1a, x0a) + dot(w1b, x0b)), a10);
                a11 = fma(d1, float(dot(w1a, x1a) + dot(w1b, x1b)), a11);
                a12 = fma(d1, float(dot(w1a, x2a) + dot(w1b, x2b)), a12);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        if (lane == 0) {
            Y[row0] = a00 * p.scale;
            Y[ulong(p.ne1) + row0] = a01 * p.scale;
            Y[ulong(2 * p.ne1) + row0] = a02 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale;
            Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
            Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale;
        }
    }
}

// B=4 specialized Q8_0 GEMV for MTP=3 verify (2 rows/SG + threadgroup sX[4*256] -> ~135 GB/s, 2.9x faster!)
// Grid: (ceil(ne1 / 8), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q8_0_r2_b4(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    device const block_q8_0* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q8_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;

    const uint blk0 = lane >> 2;
    const uint sub  = (lane & 3) * 8;
    const uint tid  = sgid * 32 + lane;

    threadgroup half sX[4 * 256];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const uint lt = tid >> 5;
    const uint li = (tid & 31) * 8;
    for (uint ib0 = 0; ib0 < n_blocks; ib0 += 8) {
        threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256 + li);
        device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + ib0 * 32 + li);
        dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r0) {
            const uint ib = ib0 + blk0;
            const uint sxo = blk0 * 32 + sub;
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + 0 * 256 + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + 0 * 256 + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 1 * 256 + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 1 * 256 + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 2 * 256 + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 2 * 256 + sxo + 4);
            half4 x3a = *reinterpret_cast<threadgroup half4*>(sX + 3 * 256 + sxo);
            half4 x3b = *reinterpret_cast<threadgroup half4*>(sX + 3 * 256 + sxo + 4);

            const float d0 = float(w0_row[ib].d);
            device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + sub);
            ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
            half4 w0a = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 w0b = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            a00 = fma(d0, float(dot(w0a, x0a) + dot(w0b, x0b)), a00);
            a01 = fma(d0, float(dot(w0a, x1a) + dot(w0b, x1b)), a01);
            a02 = fma(d0, float(dot(w0a, x2a) + dot(w0b, x2b)), a02);
            a03 = fma(d0, float(dot(w0a, x3a) + dot(w0b, x3b)), a03);

            if (has_r1) {
                const float d1 = float(w1_row[ib].d);
                device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + sub);
                ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
                half4 w1a = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8));
                half4 w1b = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8));
                a10 = fma(d1, float(dot(w1a, x0a) + dot(w1b, x0b)), a10);
                a11 = fma(d1, float(dot(w1a, x1a) + dot(w1b, x1b)), a11);
                a12 = fma(d1, float(dot(w1a, x2a) + dot(w1b, x2b)), a12);
                a13 = fma(d1, float(dot(w1a, x3a) + dot(w1b, x3b)), a13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
        if (lane == 0) {
            Y[row0] = a00 * p.scale;
            Y[ulong(p.ne1) + row0] = a01 * p.scale;
            Y[ulong(2 * p.ne1) + row0] = a02 * p.scale;
            Y[ulong(3 * p.ne1) + row0] = a03 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale;
            Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
            Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale;
            Y[ulong(3 * p.ne1) + row0 + 1] = a13 * p.scale;
        }
    }
}

// Fast B=1 Q4_0 GEMV (2 rows/SG, half4 dot) for optional Q4_0 draft LM head (~1.5 ms vs 2.84 ms!)
// Grid: (ceil(ne1 / 8), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q4_0_r2_b1(
    device const block_q4_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;

    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK4_0;
    device const block_q4_0* w0_row = W + ulong(row0) * n_blocks;
    device const block_q4_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : w0_row;

    const uint blk0 = lane >> 2;
    const uint il   = lane & 3;
    const uint lo_off = il * 4;
    const uint hi_off = 16 + il * 4;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        device const float* xb = X + ib * 32;
        half4 xl = half4(*reinterpret_cast<device const float4*>(xb + lo_off));
        half4 xh = half4(*reinterpret_cast<device const float4*>(xb + hi_off));

        {
            device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + lo_off);
            ushort u0 = s0[0], u1 = s0[1];
            half4 wl = half4(int(u0 & 0xFu) - 8, int((u0 >> 8) & 0xFu) - 8, int(u1 & 0xFu) - 8, int((u1 >> 8) & 0xFu) - 8);
            half4 wh = half4(int((u0 >> 4) & 0xFu) - 8, int(u0 >> 12) - 8, int((u1 >> 4) & 0xFu) - 8, int(u1 >> 12) - 8);
            a0 = fma(float(w0_row[ib].d), float(dot(wl, xl) + dot(wh, xh)), a0);
        }
        if (has_r1) {
            device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + lo_off);
            ushort v0 = s1[0], v1 = s1[1];
            half4 wl = half4(int(v0 & 0xFu) - 8, int((v0 >> 8) & 0xFu) - 8, int(v1 & 0xFu) - 8, int((v1 >> 8) & 0xFu) - 8);
            half4 wh = half4(int((v0 >> 4) & 0xFu) - 8, int(v0 >> 12) - 8, int((v1 >> 4) & 0xFu) - 8, int(v1 >> 12) - 8);
            a1 = fma(float(w1_row[ib].d), float(dot(wl, xl) + dot(wh, xh)), a1);
        }
    }
    a0 = simd_sum(a0);
    if (has_r1) a1 = simd_sum(a1);
    if (lane == 0) {
        Y[row0] = a0 * p.scale;
        if (has_r1) Y[row0 + 1] = a1 * p.scale;
    }
}

// General B=1..4 Q8_0 GEMV (used for B=5..15 & test_kernels)
kernel void gemv_q8_0_r2(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const uint tok0 = tgid.y * 4;
    if (row0 >= p.ne1 || tok0 >= p.n_tok) return;

    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK8_0;
    device const block_q8_0* w0_row = W + ulong(row0) * n_blocks;
    device const block_q8_0* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : w0_row;
    device const float* x_base = X + ulong(tok0) * p.ne0;

    const uint blk0 = lane >> 2;
    const uint sub  = (lane & 3) * 8;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        const float d0 = float(w0_row[ib].d);
        const float d1 = has_r1 ? float(w1_row[ib].d) : 0.0f;
        device const ushort* s0 = reinterpret_cast<device const ushort*>(w0_row[ib].qs + sub);
        ushort u0 = s0[0], u1 = s0[1], u2 = s0[2], u3 = s0[3];
        half4 w0a = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 w0b = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        half4 w1a = half4(0), w1b = half4(0);
        if (has_r1) {
            device const ushort* s1 = reinterpret_cast<device const ushort*>(w1_row[ib].qs + sub);
            ushort v0 = s1[0], v1 = s1[1], v2 = s1[2], v3 = s1[3];
            w1a = half4(int8_t(v0 & 0xFFu), int8_t(v0 >> 8), int8_t(v1 & 0xFFu), int8_t(v1 >> 8));
            w1b = half4(int8_t(v2 & 0xFFu), int8_t(v2 >> 8), int8_t(v3 & 0xFFu), int8_t(v3 >> 8));
        }
        const uint x_off = ib * 32 + sub;
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(x_base + b * p.ne0 + x_off);
            half4 x0 = half4(xv[0]), x1 = half4(xv[1]);
            acc0[b] = fma(d0, float(dot(w0a, x0) + dot(w0b, x1)), acc0[b]);
            if (has_r1) acc1[b] = fma(d1, float(dot(w1a, x0) + dot(w1b, x1)), acc1[b]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        float v0 = simd_sum(acc0[b]);
        float v1 = has_r1 ? simd_sum(acc1[b]) : 0.0f;
        if (lane == 0) {
            Y[ulong(tok0 + b) * p.ne1 + row0] = v0 * p.scale;
            if (has_r1) Y[ulong(tok0 + b) * p.ne1 + row0 + 1] = v1 * p.scale;
        }
    }
}

// ============================================================================
// Cooperative 4-SG 1-row/TG HC down_inject GEMV (ne0=8192, ne1=260 or 256)!
// Launches 260 TGs (vs 33 TGs before -> 8x GPU parallelism -> ~170 GB/s!)
// Grid: (ne1, 1, 1), Threadgroup: (32, 4, 1).
// ============================================================================
kernel void gemv_q8_0_hc_down_b1(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  row                           [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.ne1) return;

    const uint n_blocks = p.ne0 / QK8_0;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q8_0* w_row = W + ulong(row) * n_blocks;
    const uint ib0 = sgid * 8 + (lane >> 2);
    const uint sub = (lane & 3) * 8;

    float a0 = 0.0f;
    for (uint ib = ib0; ib < n_blocks; ib += 32) {
        device const float4* xv = reinterpret_cast<device const float4*>(X + ib * 32 + sub);
        half4 x0 = half4(xv[0]), x1 = half4(xv[1]);
        device const ushort* s = reinterpret_cast<device const ushort*>(w_row[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        a0 = fma(float(w_row[ib].d), float(dot(wa, x0) + dot(wb, x1)), a0);
    }
    a0 = simd_sum(a0);
    threadgroup float sp[4];
    if (lane == 0) sp[sgid] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        float tot = (sp[0] + sp[1] + sp[2] + sp[3]) * p.scale;
        store_hc_down_val(row, 0, tot, low_rank, hc_cnt, lo_out, inject_out);
    }
}

kernel void gemv_q8_0_hc_down_b2(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  row                           [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.ne1) return;

    const uint n_blocks = p.ne0 / QK8_0;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q8_0* w_row = W + ulong(row) * n_blocks;
    const uint ib0 = sgid * 8 + (lane >> 2);
    const uint sub = (lane & 3) * 8;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint ib = ib0; ib < n_blocks; ib += 32) {
        const float d = float(w_row[ib].d);
        device const ushort* s = reinterpret_cast<device const ushort*>(w_row[ib].qs + sub);
        ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
        half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));

        const uint xo = ib * 32 + sub;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(X + ulong(p.ne0) + xo);
        a0 = fma(d, float(dot(wa, half4(xv0[0])) + dot(wb, half4(xv0[1]))), a0);
        a1 = fma(d, float(dot(wa, half4(xv1[0])) + dot(wb, half4(xv1[1]))), a1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    threadgroup float sp0[4], sp1[4];
    if (lane == 0) { sp0[sgid] = a0; sp1[sgid] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        store_hc_down_val(row, 0, (sp0[0] + sp0[1] + sp0[2] + sp0[3]) * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        store_hc_down_val(row, 1, (sp1[0] + sp1[1] + sp1[2] + sp1[3]) * p.scale, low_rank, hc_cnt, lo_out, inject_out);
    }
}

// Staged-sX 4-rows/TG HC down_inject for B=3 & B=4 (4x fewer X reads -> -0.55 ms at B=3, -1.55 ms at B=4!)
// Grid: (ceil(ne1 / 4), 1, 1), Threadgroup: (32, 4, 1).
kernel void gemv_q8_0_hc_down_b3(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    const bool valid = (row < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q8_0* w_row = valid ? (W + ulong(row) * n_blocks) : W;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[3 * 256];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint ib0 = 0; ib0 < n_blocks; ib0 += 8) {
        if (lt < 3) {
            threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256 + li);
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + ib0 * 32 + li);
            dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            const uint ib = ib0 + blk0;
            const uint sxo = blk0 * 32 + sub;
            const float d = float(w_row[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(w_row[ib].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512 + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512 + sxo + 4);
            a0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), a0);
            a1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), a1);
            a2 = fma(d, float(dot(wa, x2a) + dot(wb, x2b)), a2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
        if (lane == 0) {
            store_hc_down_val(row, 0, a0 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 1, a1 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 2, a2 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

kernel void gemv_q8_0_hc_down_b4(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    const bool valid = (row < p.ne1);
    const uint n_blocks = p.ne0 / QK8_0;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q8_0* w_row = valid ? (W + ulong(row) * n_blocks) : W;
    const uint blk0 = lane >> 2, sub = (lane & 3) * 8;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[4 * 256];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint ib0 = 0; ib0 < n_blocks; ib0 += 8) {
        threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256 + li);
        device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + ib0 * 32 + li);
        dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            const uint ib = ib0 + blk0;
            const uint sxo = blk0 * 32 + sub;
            const float d = float(w_row[ib].d);
            device const ushort* s = reinterpret_cast<device const ushort*>(w_row[ib].qs + sub);
            ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
            half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
            half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256 + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512 + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512 + sxo + 4);
            half4 x3a = *reinterpret_cast<threadgroup half4*>(sX + 768 + sxo);
            half4 x3b = *reinterpret_cast<threadgroup half4*>(sX + 768 + sxo + 4);
            a0 = fma(d, float(dot(wa, x0a) + dot(wb, x0b)), a0);
            a1 = fma(d, float(dot(wa, x1a) + dot(wb, x1b)), a1);
            a2 = fma(d, float(dot(wa, x2a) + dot(wb, x2b)), a2);
            a3 = fma(d, float(dot(wa, x3a) + dot(wb, x3b)), a3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            store_hc_down_val(row, 0, a0 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 1, a1 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 2, a2 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 3, a3 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

// ============================================================================
// Fused hc_up [256 -> 8192] + hc_pre_gated_mean (decode B = 1..4)!
// Eliminates 81 dispatches + all hc_gate_buf writes/reads!
// Since ne0 = 256 = 8 exact Q8_0 blocks, each 32-lane SG computes all 4 streams
// in a single loop-free shot!
// Grid: (hidden / 4 = 512, 1, 1), Threadgroup: (32, 4, 1).
// ============================================================================
inline float hc_up_stream_dot(device const block_q8_0* w_row, uint ib, uint sub, half4 x0, half4 x1) {
    device const ushort* s = reinterpret_cast<device const ushort*>(w_row[ib].qs + sub);
    ushort u0 = s[0], u1 = s[1], u2 = s[2], u3 = s[3];
    half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
    half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
    return simd_sum(float(w_row[ib].d) * float(dot(wa, x0) + dot(wb, x1)));
}

kernel void gemv_q8_0_hc_up_pre_b1(
    device const block_q8_0* W_up  [[buffer(0)]],  // [4 * hidden, 8 blocks]
    device const float*      lo    [[buffer(1)]],  // [1, 256]
    device const float*      xn    [[buffer(2)]],  // [1, 4, hidden]
    device float*            mixed [[buffer(3)]],  // [1, hidden]
    constant uint&           hidden[[buffer(4)]],  // 2048
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2;
    const uint sub = (lane & 3) * 8;
    device const float4* xv = reinterpret_cast<device const float4*>(lo + ib * 32 + sub);
    half4 x0 = half4(xv[0]), x1 = half4(xv[1]);

    float acc = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        float g = hc_up_stream_dot(W_up + ulong(s * hidden + d) * 8u, ib, sub, x0, x1);
        if (lane == 0) acc += xn[s * hidden + d] * sigmoid_f32(g);
    }
    if (lane == 0) mixed[d] = acc * 0.25f;
}

kernel void gemv_q8_0_hc_up_pre_b2(
    device const block_q8_0* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],  // [2, 256]
    device const float*      xn    [[buffer(2)]],  // [2, 4, hidden]
    device float*            mixed [[buffer(3)]],  // [2, hidden]
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2;
    const uint sub = (lane & 3) * 8;
    const uint xo = ib * 32 + sub;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        device const block_q8_0* wr = W_up + ulong(s * hidden + d) * 8u;
        const float wd = float(wr[ib].d);
        device const ushort* sp = reinterpret_cast<device const ushort*>(wr[ib].qs + sub);
        ushort u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
        half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        float g0 = simd_sum(wd * float(dot(wa, x0a) + dot(wb, x0b)));
        float g1 = simd_sum(wd * float(dot(wa, x1a) + dot(wb, x1b)));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
        }
    }
    if (lane == 0) {
        mixed[d] = acc0 * 0.25f;
        mixed[hidden + d] = acc1 * 0.25f;
    }
}

kernel void gemv_q8_0_hc_up_pre_b3(
    device const block_q8_0* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2;
    const uint sub = (lane & 3) * 8;
    const uint xo = ib * 32 + sub;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    device const float4* xv2 = reinterpret_cast<device const float4*>(lo + 512u + xo);
    half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
    half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        device const block_q8_0* wr = W_up + ulong(s * hidden + d) * 8u;
        const float wd = float(wr[ib].d);
        device const ushort* sp = reinterpret_cast<device const ushort*>(wr[ib].qs + sub);
        ushort u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
        half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        float g0 = simd_sum(wd * float(dot(wa, x0a) + dot(wb, x0b)));
        float g1 = simd_sum(wd * float(dot(wa, x1a) + dot(wb, x1b)));
        float g2 = simd_sum(wd * float(dot(wa, x2a) + dot(wb, x2b)));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
            acc2 += xn[8 * hidden + s * hidden + d] * sigmoid_f32(g2);
        }
    }
    if (lane == 0) {
        mixed[d] = acc0 * 0.25f;
        mixed[hidden + d] = acc1 * 0.25f;
        mixed[2 * hidden + d] = acc2 * 0.25f;
    }
}

kernel void gemv_q8_0_hc_up_pre_b4(
    device const block_q8_0* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2;
    const uint sub = (lane & 3) * 8;
    const uint xo = ib * 32 + sub;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    device const float4* xv2 = reinterpret_cast<device const float4*>(lo + 512u + xo);
    device const float4* xv3 = reinterpret_cast<device const float4*>(lo + 768u + xo);
    half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
    half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);
    half4 x3a = half4(xv3[0]), x3b = half4(xv3[1]);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        device const block_q8_0* wr = W_up + ulong(s * hidden + d) * 8u;
        const float wd = float(wr[ib].d);
        device const ushort* sp = reinterpret_cast<device const ushort*>(wr[ib].qs + sub);
        ushort u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
        half4 wa = half4(int8_t(u0 & 0xFFu), int8_t(u0 >> 8), int8_t(u1 & 0xFFu), int8_t(u1 >> 8));
        half4 wb = half4(int8_t(u2 & 0xFFu), int8_t(u2 >> 8), int8_t(u3 & 0xFFu), int8_t(u3 >> 8));
        float g0 = simd_sum(wd * float(dot(wa, x0a) + dot(wb, x0b)));
        float g1 = simd_sum(wd * float(dot(wa, x1a) + dot(wb, x1b)));
        float g2 = simd_sum(wd * float(dot(wa, x2a) + dot(wb, x2b)));
        float g3 = simd_sum(wd * float(dot(wa, x3a) + dot(wb, x3b)));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
            acc2 += xn[8 * hidden + s * hidden + d] * sigmoid_f32(g2);
            acc3 += xn[12 * hidden + s * hidden + d] * sigmoid_f32(g3);
        }
    }
    if (lane == 0) {
        mixed[d] = acc0 * 0.25f;
        mixed[hidden + d] = acc1 * 0.25f;
        mixed[2 * hidden + d] = acc2 * 0.25f;
        mixed[3 * hidden + d] = acc3 * 0.25f;
    }
}

// General B=5..15 HC down_inject GEMV
kernel void gemv_q8_0_hc_down(
    device const block_q8_0* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;

    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK8_0;
    const uint hc_cnt = p.ne1 - low_rank;
    float acc[4];
    dot_q8_0_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);

    if (lane == 0) {
        for (uint b = 0; b < B; ++b) {
            store_hc_down_val(row, tok0 + b, acc[b] * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

kernel void gemv_q8_0(
    device const block_q8_0* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;

    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK8_0;
    float acc[4];
    dot_q8_0_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);

    if (lane == 0) {
        for (uint b = 0; b < B; ++b) Y[ulong(tok0 + b) * p.ne1 + row] = acc[b] * p.scale;
    }
}

kernel void gemv_q4_K(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK_K;
    float acc[4];
    dot_q4_K_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);
    if (lane == 0) for (uint b = 0; b < B; ++b) Y[ulong(tok0 + b) * p.ne1 + row] = acc[b] * p.scale;
}

// ============================================================================
// Apple M1 Pro Specialized SWAR Q6_K GEMV Kernels (2 rows/SG, 2 super-blocks/iter)
// block_q6_K is 210 bytes (2-byte aligned, NEVER 4-byte aligned): uses packed_ushort2!
// Target: output.weight [248320 x 2048] (417 MB -> ~2.4 ms / 171 GB/s exact verify!)
// ============================================================================
inline float q6_K_swar_dot_h4(device const block_q6_K* blk, uint h, uint l, uint is,
                              half4 x0, half4 x1, half4 x2, half4 x3) {
    packed_ushort2 ql0p = *reinterpret_cast<device const packed_ushort2*>(blk->ql + h * 64u + l);
    packed_ushort2 ql1p = *reinterpret_cast<device const packed_ushort2*>(blk->ql + h * 64u + 32u + l);
    packed_ushort2 qhp  = *reinterpret_cast<device const packed_ushort2*>(blk->qh + h * 32u + l);
    uint ql0 = uint(ql0p.x) | (uint(ql0p.y) << 16);
    uint ql1 = uint(ql1p.x) | (uint(ql1p.y) << 16);
    uint qh  = uint(qhp.x)  | (uint(qhp.y)  << 16);
    uint q0_u = (ql0 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
    uint q1_u = (ql1 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
    uint q2_u = ((ql0 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    uint q3_u = ((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
    half4 w0 = half4(as_type<uchar4>(q0_u)) - 32.0h;
    half4 w1 = half4(as_type<uchar4>(q1_u)) - 32.0h;
    half4 w2 = half4(as_type<uchar4>(q2_u)) - 32.0h;
    half4 w3 = half4(as_type<uchar4>(q3_u)) - 32.0h;
    device const int8_t* sc = blk->scales + h * 8u + is;
    float sub = float(sc[0]) * float(dot(w0, x0))
              + float(sc[2]) * float(dot(w1, x1))
              + float(sc[4]) * float(dot(w2, x2))
              + float(sc[6]) * float(dot(w3, x3));
    return float(blk->d) * sub;
}

inline void q6_K_swar_unpack_h4(device const block_q6_K* blk, uint h, uint l, uint is,
                                thread float& d, thread float& s0, thread float& s1, thread float& s2, thread float& s3,
                                thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3) {
    packed_ushort2 ql0p = *reinterpret_cast<device const packed_ushort2*>(blk->ql + h * 64u + l);
    packed_ushort2 ql1p = *reinterpret_cast<device const packed_ushort2*>(blk->ql + h * 64u + 32u + l);
    packed_ushort2 qhp  = *reinterpret_cast<device const packed_ushort2*>(blk->qh + h * 32u + l);
    uint ql0 = uint(ql0p.x) | (uint(ql0p.y) << 16);
    uint ql1 = uint(ql1p.x) | (uint(ql1p.y) << 16);
    uint qh  = uint(qhp.x)  | (uint(qhp.y)  << 16);
    uint q0_u = (ql0 & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
    uint q1_u = (ql1 & 0x0F0F0F0Fu) | ((qh & 0x0C0C0C0Cu) << 2);
    uint q2_u = ((ql0 >> 4) & 0x0F0F0F0Fu) | (qh & 0x30303030u);
    uint q3_u = ((ql1 >> 4) & 0x0F0F0F0Fu) | ((qh & 0xC0C0C0C0u) >> 2);
    w0 = half4(as_type<uchar4>(q0_u)) - 32.0h;
    w1 = half4(as_type<uchar4>(q1_u)) - 32.0h;
    w2 = half4(as_type<uchar4>(q2_u)) - 32.0h;
    w3 = half4(as_type<uchar4>(q3_u)) - 32.0h;
    device const int8_t* sc = blk->scales + h * 8u + is;
    s0 = float(sc[0]); s1 = float(sc[2]); s2 = float(sc[4]); s3 = float(sc[6]);
    d = float(blk->d);
}

kernel void gemv_q6_K_r2_b1(
    device const block_q6_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint nb = p.ne0 / QK_K;
    const uint sb0 = lane >> 4, h = (lane >> 3) & 1u, il = lane & 7u, l = il * 4u, is = il >> 2;
    device const block_q6_K* w0 = W + ulong(row0) * nb;
    device const block_q6_K* w1 = has_r1 ? (W + ulong(row0 + 1) * nb) : w0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint sb = sb0; sb < nb; sb += 2u) {
        device const float* xb = X + sb * 256u + h * 128u + l;
        half4 x0 = half4(*reinterpret_cast<device const float4*>(xb));
        half4 x1 = half4(*reinterpret_cast<device const float4*>(xb + 32u));
        half4 x2 = half4(*reinterpret_cast<device const float4*>(xb + 64u));
        half4 x3 = half4(*reinterpret_cast<device const float4*>(xb + 96u));
        a0 += q6_K_swar_dot_h4(w0 + sb, h, l, is, x0, x1, x2, x3);
        if (has_r1) a1 += q6_K_swar_dot_h4(w1 + sb, h, l, is, x0, x1, x2, x3);
    }
    a0 = simd_sum(a0);
    if (has_r1) a1 = simd_sum(a1);
    if (lane == 0) {
        Y[row0] = a0 * p.scale;
        if (has_r1) Y[row0 + 1] = a1 * p.scale;
    }
}

kernel void gemv_q6_K_r2_b2(
    device const block_q6_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint nb = p.ne0 / QK_K;
    const uint sb0 = lane >> 4, h = (lane >> 3) & 1u, il = lane & 7u, l = il * 4u, is = il >> 2;
    const uint tid = sgid * 32 + lane;
    device const block_q6_K* w0 = valid_r0 ? (W + ulong(row0) * nb) : W;
    device const block_q6_K* w1 = has_r1 ? (W + ulong(row0 + 1) * nb) : W;

    threadgroup half sX[2 * 512];
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    for (uint sbb = 0; sbb < nb; sbb += 2u) {
        #pragma unroll
        for (uint b = 0; b < 2u; ++b) {
            *reinterpret_cast<threadgroup half4*>(sX + b * 512u + tid * 4u) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(b) * p.ne0 + sbb * 256u + tid * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            const uint xo = sb0 * 256u + h * 128u + l;
            half4 x00 = *reinterpret_cast<threadgroup half4*>(sX + xo);
            half4 x01 = *reinterpret_cast<threadgroup half4*>(sX + xo + 32u);
            half4 x02 = *reinterpret_cast<threadgroup half4*>(sX + xo + 64u);
            half4 x03 = *reinterpret_cast<threadgroup half4*>(sX + xo + 96u);
            half4 x10 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo);
            half4 x11 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 32u);
            half4 x12 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 64u);
            half4 x13 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 96u);
            float d, s0, s1, s2, s3; half4 q0, q1, q2, q3;
            q6_K_swar_unpack_h4(w0 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
            a00 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a00);
            a01 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a01);
            if (has_r1) {
                q6_K_swar_unpack_h4(w1 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
                a10 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a10);
                a11 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        if (lane == 0) { Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (lane == 0) { Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; }
    }
}

kernel void gemv_q6_K_r2_b3(
    device const block_q6_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint nb = p.ne0 / QK_K;
    const uint sb0 = lane >> 4, h = (lane >> 3) & 1u, il = lane & 7u, l = il * 4u, is = il >> 2;
    const uint tid = sgid * 32 + lane;
    device const block_q6_K* w0 = valid_r0 ? (W + ulong(row0) * nb) : W;
    device const block_q6_K* w1 = has_r1 ? (W + ulong(row0 + 1) * nb) : W;

    threadgroup half sX[3 * 512];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;

    for (uint sbb = 0; sbb < nb; sbb += 2u) {
        #pragma unroll
        for (uint b = 0; b < 3u; ++b) {
            *reinterpret_cast<threadgroup half4*>(sX + b * 512u + tid * 4u) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(b) * p.ne0 + sbb * 256u + tid * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            const uint xo = sb0 * 256u + h * 128u + l;
            half4 x00 = *reinterpret_cast<threadgroup half4*>(sX + xo);
            half4 x01 = *reinterpret_cast<threadgroup half4*>(sX + xo + 32u);
            half4 x02 = *reinterpret_cast<threadgroup half4*>(sX + xo + 64u);
            half4 x03 = *reinterpret_cast<threadgroup half4*>(sX + xo + 96u);
            half4 x10 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo);
            half4 x11 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 32u);
            half4 x12 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 64u);
            half4 x13 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 96u);
            half4 x20 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo);
            half4 x21 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 32u);
            half4 x22 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 64u);
            half4 x23 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 96u);
            float d, s0, s1, s2, s3; half4 q0, q1, q2, q3;
            q6_K_swar_unpack_h4(w0 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
            a00 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a00);
            a01 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a01);
            a02 = fma(d, s0 * float(dot(q0, x20)) + s1 * float(dot(q1, x21)) + s2 * float(dot(q2, x22)) + s3 * float(dot(q3, x23)), a02);
            if (has_r1) {
                q6_K_swar_unpack_h4(w1 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
                a10 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a10);
                a11 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a11);
                a12 = fma(d, s0 * float(dot(q0, x20)) + s1 * float(dot(q1, x21)) + s2 * float(dot(q2, x22)) + s3 * float(dot(q3, x23)), a12);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        if (lane == 0) {
            Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; Y[ulong(2 * p.ne1) + row0] = a02 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale;
        }
    }
}

kernel void gemv_q6_K_r2_b4(
    device const block_q6_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint nb = p.ne0 / QK_K;
    const uint sb0 = lane >> 4, h = (lane >> 3) & 1u, il = lane & 7u, l = il * 4u, is = il >> 2;
    const uint tid = sgid * 32 + lane;
    device const block_q6_K* w0 = valid_r0 ? (W + ulong(row0) * nb) : W;
    device const block_q6_K* w1 = has_r1 ? (W + ulong(row0 + 1) * nb) : W;

    threadgroup half sX[4 * 512];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint sbb = 0; sbb < nb; sbb += 2u) {
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            *reinterpret_cast<threadgroup half4*>(sX + b * 512u + tid * 4u) =
                half4(*reinterpret_cast<device const float4*>(X + ulong(b) * p.ne0 + sbb * 256u + tid * 4u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            const uint xo = sb0 * 256u + h * 128u + l;
            half4 x00 = *reinterpret_cast<threadgroup half4*>(sX + xo);
            half4 x01 = *reinterpret_cast<threadgroup half4*>(sX + xo + 32u);
            half4 x02 = *reinterpret_cast<threadgroup half4*>(sX + xo + 64u);
            half4 x03 = *reinterpret_cast<threadgroup half4*>(sX + xo + 96u);
            half4 x10 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo);
            half4 x11 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 32u);
            half4 x12 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 64u);
            half4 x13 = *reinterpret_cast<threadgroup half4*>(sX + 512u + xo + 96u);
            half4 x20 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo);
            half4 x21 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 32u);
            half4 x22 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 64u);
            half4 x23 = *reinterpret_cast<threadgroup half4*>(sX + 1024u + xo + 96u);
            half4 x30 = *reinterpret_cast<threadgroup half4*>(sX + 1536u + xo);
            half4 x31 = *reinterpret_cast<threadgroup half4*>(sX + 1536u + xo + 32u);
            half4 x32 = *reinterpret_cast<threadgroup half4*>(sX + 1536u + xo + 64u);
            half4 x33 = *reinterpret_cast<threadgroup half4*>(sX + 1536u + xo + 96u);
            float d, s0, s1, s2, s3; half4 q0, q1, q2, q3;
            q6_K_swar_unpack_h4(w0 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
            a00 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a00);
            a01 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a01);
            a02 = fma(d, s0 * float(dot(q0, x20)) + s1 * float(dot(q1, x21)) + s2 * float(dot(q2, x22)) + s3 * float(dot(q3, x23)), a02);
            a03 = fma(d, s0 * float(dot(q0, x30)) + s1 * float(dot(q1, x31)) + s2 * float(dot(q2, x32)) + s3 * float(dot(q3, x33)), a03);
            if (has_r1) {
                q6_K_swar_unpack_h4(w1 + sbb + sb0, h, l, is, d, s0, s1, s2, s3, q0, q1, q2, q3);
                a10 = fma(d, s0 * float(dot(q0, x00)) + s1 * float(dot(q1, x01)) + s2 * float(dot(q2, x02)) + s3 * float(dot(q3, x03)), a10);
                a11 = fma(d, s0 * float(dot(q0, x10)) + s1 * float(dot(q1, x11)) + s2 * float(dot(q2, x12)) + s3 * float(dot(q3, x13)), a11);
                a12 = fma(d, s0 * float(dot(q0, x20)) + s1 * float(dot(q1, x21)) + s2 * float(dot(q2, x22)) + s3 * float(dot(q3, x23)), a12);
                a13 = fma(d, s0 * float(dot(q0, x30)) + s1 * float(dot(q1, x31)) + s2 * float(dot(q2, x32)) + s3 * float(dot(q3, x33)), a13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
        if (lane == 0) {
            Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale;
            Y[ulong(2 * p.ne1) + row0] = a02 * p.scale; Y[ulong(3 * p.ne1) + row0] = a03 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
            Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale; Y[ulong(3 * p.ne1) + row0 + 1] = a13 * p.scale;
        }
    }
}

kernel void gemv_q6_K(
    device const block_q6_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK_K;
    float acc[4];
    dot_q6_K_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);
    if (lane == 0) for (uint b = 0; b < B; ++b) Y[ulong(tok0 + b) * p.ne1 + row] = acc[b] * p.scale;
}

// ============================================================================
// Apple M1 Pro Specialized Q4_K GEMV + HC Mix Kernels (blk.40 MTP layer!)
// 8-byte aligned uint2 qs loads + factored d1*dot(q,x) - m1*sum(x).
// ============================================================================
inline float q4_K_sb_dot_h4(device const block_q4_K* blk, uint ib, uint q_off, uint sh,
                            half4 x0, half4 x1, float sx) {
    uint8_t sc, m;
    get_scale_min_k4(ib, blk->scales, sc, m);
    const float d1 = float(blk->d) * float(sc);
    const float m1 = float(blk->dmin) * float(m);
    const uint2 q64 = *reinterpret_cast<device const uint2*>(blk->qs + q_off);
    const half4 q0 = half4((q64.x >> sh) & 0xFu, (q64.x >> (sh + 8u)) & 0xFu, (q64.x >> (sh + 16u)) & 0xFu, (q64.x >> (sh + 24u)) & 0xFu);
    const half4 q1 = half4((q64.y >> sh) & 0xFu, (q64.y >> (sh + 8u)) & 0xFu, (q64.y >> (sh + 16u)) & 0xFu, (q64.y >> (sh + 24u)) & 0xFu);
    return fma(d1, float(dot(q0, x0) + dot(q1, x1)), -m1 * sx);
}

inline void q4_K_unpack_q_pair(device const block_q4_K* blk, uint ib, uint q_off, uint sh,
                               thread float& d1, thread float& m1, thread half4& q0, thread half4& q1) {
    uint8_t sc, m;
    get_scale_min_k4(ib, blk->scales, sc, m);
    d1 = float(blk->d) * float(sc);
    m1 = float(blk->dmin) * float(m);
    const uint2 q64 = *reinterpret_cast<device const uint2*>(blk->qs + q_off);
    q0 = half4((q64.x >> sh) & 0xFu, (q64.x >> (sh + 8u)) & 0xFu, (q64.x >> (sh + 16u)) & 0xFu, (q64.x >> (sh + 24u)) & 0xFu);
    q1 = half4((q64.y >> sh) & 0xFu, (q64.y >> (sh + 8u)) & 0xFu, (q64.y >> (sh + 16u)) & 0xFu, (q64.y >> (sh + 24u)) & 0xFu);
}

kernel void gemv_q4_K_r2_b1(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    device const block_q4_K* w0_row = W + ulong(row0) * n_blocks;
    device const block_q4_K* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : w0_row;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint elem_off = ib * 32u + il * 8u;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        device const float4* xv = reinterpret_cast<device const float4*>(X + sb * 256u + elem_off);
        const half4 x0 = half4(xv[0]), x1 = half4(xv[1]);
        const float4 xs = xv[0] + xv[1];
        const float sx = (xs.x + xs.y) + (xs.z + xs.w);
        a0 += q4_K_sb_dot_h4(w0_row + sb, ib, q_off, sh, x0, x1, sx);
        if (has_r1) a1 += q4_K_sb_dot_h4(w1_row + sb, ib, q_off, sh, x0, x1, sx);
    }
    a0 = simd_sum(a0);
    if (has_r1) a1 = simd_sum(a1);
    if (lane == 0) {
        Y[row0] = a0 * p.scale;
        if (has_r1) Y[row0 + 1] = a1 * p.scale;
    }
}

kernel void gemv_q4_K_r2_b2(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    device const block_q4_K* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q4_K* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint sxo = ib * 32u + il * 8u;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 6, li = (tid & 63) * 4;

    threadgroup half sX[2 * 256];
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;

    for (uint sb = 0; sb < n_blocks; ++sb) {
        *reinterpret_cast<threadgroup half4*>(sX + lt * 256u + li) =
            half4(*reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + sb * 256u + li));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo + 4);
            half4 s0h = x0a + x0b, s1h = x1a + x1b;
            float sx0 = float(s0h.x + s0h.y) + float(s0h.z + s0h.w);
            float sx1 = float(s1h.x + s1h.y) + float(s1h.z + s1h.w);
            float d0, m0; half4 q0a, q0b;
            q4_K_unpack_q_pair(w0_row + sb, ib, q_off, sh, d0, m0, q0a, q0b);
            a00 += fma(d0, float(dot(q0a, x0a) + dot(q0b, x0b)), -m0 * sx0);
            a01 += fma(d0, float(dot(q0a, x1a) + dot(q0b, x1b)), -m0 * sx1);
            if (has_r1) {
                float d1, m1; half4 q1a, q1b;
                q4_K_unpack_q_pair(w1_row + sb, ib, q_off, sh, d1, m1, q1a, q1b);
                a10 += fma(d1, float(dot(q1a, x0a) + dot(q1b, x0b)), -m1 * sx0);
                a11 += fma(d1, float(dot(q1a, x1a) + dot(q1b, x1b)), -m1 * sx1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01);
        if (lane == 0) { Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (lane == 0) { Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; }
    }
}

kernel void gemv_q4_K_r2_b3(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    device const block_q4_K* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q4_K* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint sxo = ib * 32u + il * 8u;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[3 * 256];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;

    for (uint sb = 0; sb < n_blocks; ++sb) {
        if (lt < 3) {
            threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256u + li);
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + sb * 256u + li);
            dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo + 4);
            half4 s0h = x0a + x0b, s1h = x1a + x1b, s2h = x2a + x2b;
            float sx0 = float(s0h.x + s0h.y) + float(s0h.z + s0h.w);
            float sx1 = float(s1h.x + s1h.y) + float(s1h.z + s1h.w);
            float sx2 = float(s2h.x + s2h.y) + float(s2h.z + s2h.w);
            float d0, m0; half4 q0a, q0b;
            q4_K_unpack_q_pair(w0_row + sb, ib, q_off, sh, d0, m0, q0a, q0b);
            a00 += fma(d0, float(dot(q0a, x0a) + dot(q0b, x0b)), -m0 * sx0);
            a01 += fma(d0, float(dot(q0a, x1a) + dot(q0b, x1b)), -m0 * sx1);
            a02 += fma(d0, float(dot(q0a, x2a) + dot(q0b, x2b)), -m0 * sx2);
            if (has_r1) {
                float d1, m1; half4 q1a, q1b;
                q4_K_unpack_q_pair(w1_row + sb, ib, q_off, sh, d1, m1, q1a, q1b);
                a10 += fma(d1, float(dot(q1a, x0a) + dot(q1b, x0b)), -m1 * sx0);
                a11 += fma(d1, float(dot(q1a, x1a) + dot(q1b, x1b)), -m1 * sx1);
                a12 += fma(d1, float(dot(q1a, x2a) + dot(q1b, x2b)), -m1 * sx2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
        if (lane == 0) {
            Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; Y[ulong(2 * p.ne1) + row0] = a02 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale;
        }
    }
}

kernel void gemv_q4_K_r2_b4(
    device const block_q4_K* W     [[buffer(0)]],
    device const float*      X     [[buffer(1)]],
    device float*            Y     [[buffer(2)]],
    constant GemvParams&     p     [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    const bool valid_r0 = (row0 < p.ne1);
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    device const block_q4_K* w0_row = valid_r0 ? (W + ulong(row0) * n_blocks) : W;
    device const block_q4_K* w1_row = has_r1 ? (W + ulong(row0 + 1) * n_blocks) : W;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint sxo = ib * 32u + il * 8u;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[4 * 256];
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    for (uint sb = 0; sb < n_blocks; ++sb) {
        threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256u + li);
        device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + sb * 256u + li);
        dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_r0) {
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo + 4);
            half4 x3a = *reinterpret_cast<threadgroup half4*>(sX + 768u + sxo);
            half4 x3b = *reinterpret_cast<threadgroup half4*>(sX + 768u + sxo + 4);
            half4 s0h = x0a + x0b, s1h = x1a + x1b, s2h = x2a + x2b, s3h = x3a + x3b;
            float sx0 = float(s0h.x + s0h.y) + float(s0h.z + s0h.w);
            float sx1 = float(s1h.x + s1h.y) + float(s1h.z + s1h.w);
            float sx2 = float(s2h.x + s2h.y) + float(s2h.z + s2h.w);
            float sx3 = float(s3h.x + s3h.y) + float(s3h.z + s3h.w);
            float d0, m0; half4 q0a, q0b;
            q4_K_unpack_q_pair(w0_row + sb, ib, q_off, sh, d0, m0, q0a, q0b);
            a00 += fma(d0, float(dot(q0a, x0a) + dot(q0b, x0b)), -m0 * sx0);
            a01 += fma(d0, float(dot(q0a, x1a) + dot(q0b, x1b)), -m0 * sx1);
            a02 += fma(d0, float(dot(q0a, x2a) + dot(q0b, x2b)), -m0 * sx2);
            a03 += fma(d0, float(dot(q0a, x3a) + dot(q0b, x3b)), -m0 * sx3);
            if (has_r1) {
                float d1, m1; half4 q1a, q1b;
                q4_K_unpack_q_pair(w1_row + sb, ib, q_off, sh, d1, m1, q1a, q1b);
                a10 += fma(d1, float(dot(q1a, x0a) + dot(q1b, x0b)), -m1 * sx0);
                a11 += fma(d1, float(dot(q1a, x1a) + dot(q1b, x1b)), -m1 * sx1);
                a12 += fma(d1, float(dot(q1a, x2a) + dot(q1b, x2b)), -m1 * sx2);
                a13 += fma(d1, float(dot(q1a, x3a) + dot(q1b, x3b)), -m1 * sx3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_r0) {
        a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
        if (lane == 0) {
            Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale;
            Y[ulong(2 * p.ne1) + row0] = a02 * p.scale; Y[ulong(3 * p.ne1) + row0] = a03 * p.scale;
        }
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
            Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale; Y[ulong(3 * p.ne1) + row0 + 1] = a13 * p.scale;
        }
    }
}

// Cooperative 4-SG Q4_K HC down_inject GEMVs (blk.40 MTP)
kernel void gemv_q4_K_hc_down_b1(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  row                           [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.ne1) return;
    const uint n_blocks = p.ne0 / QK_K;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q4_K* w_row = W + ulong(row) * n_blocks;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint elem_off = ib * 32u + il * 8u;

    float a0 = 0.0f;
    for (uint sb = sgid; sb < n_blocks; sb += 4) {
        device const float4* xv = reinterpret_cast<device const float4*>(X + sb * 256u + elem_off);
        const float4 xs = xv[0] + xv[1];
        a0 += q4_K_sb_dot_h4(w_row + sb, ib, q_off, sh, half4(xv[0]), half4(xv[1]), (xs.x + xs.y) + (xs.z + xs.w));
    }
    a0 = simd_sum(a0);
    threadgroup float sp[4];
    if (lane == 0) sp[sgid] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        store_hc_down_val(row, 0, (sp[0] + sp[1] + sp[2] + sp[3]) * p.scale, low_rank, hc_cnt, lo_out, inject_out);
    }
}

kernel void gemv_q4_K_hc_down_b2(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  row                           [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.ne1) return;
    const uint n_blocks = p.ne0 / QK_K;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q4_K* w_row = W + ulong(row) * n_blocks;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint elem_off = ib * 32u + il * 8u;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint sb = sgid; sb < n_blocks; sb += 4) {
        float d1, m1; half4 q0, q1;
        q4_K_unpack_q_pair(w_row + sb, ib, q_off, sh, d1, m1, q0, q1);
        const uint xo = sb * 256u + elem_off;
        device const float4* xv0 = reinterpret_cast<device const float4*>(X + xo);
        device const float4* xv1 = reinterpret_cast<device const float4*>(X + ulong(p.ne0) + xo);
        const float4 s0 = xv0[0] + xv0[1], s1 = xv1[0] + xv1[1];
        a0 += fma(d1, float(dot(q0, half4(xv0[0])) + dot(q1, half4(xv0[1]))), -m1 * ((s0.x + s0.y) + (s0.z + s0.w)));
        a1 += fma(d1, float(dot(q0, half4(xv1[0])) + dot(q1, half4(xv1[1]))), -m1 * ((s1.x + s1.y) + (s1.z + s1.w)));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    threadgroup float sp0[4], sp1[4];
    if (lane == 0) { sp0[sgid] = a0; sp1[sgid] = a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0 && lane == 0) {
        store_hc_down_val(row, 0, (sp0[0] + sp0[1] + sp0[2] + sp0[3]) * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        store_hc_down_val(row, 1, (sp1[0] + sp1[1] + sp1[2] + sp1[3]) * p.scale, low_rank, hc_cnt, lo_out, inject_out);
    }
}

kernel void gemv_q4_K_hc_down_b3(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    const bool valid = (row < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q4_K* w_row = valid ? (W + ulong(row) * n_blocks) : W;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint sxo = ib * 32u + il * 8u;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[3 * 256];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        if (lt < 3) {
            threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256u + li);
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + sb * 256u + li);
            dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            float d1, m1; half4 q0, q1;
            q4_K_unpack_q_pair(w_row + sb, ib, q_off, sh, d1, m1, q0, q1);
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo + 4);
            half4 s0h = x0a + x0b, s1h = x1a + x1b, s2h = x2a + x2b;
            a0 += fma(d1, float(dot(q0, x0a) + dot(q1, x0b)), -m1 * (float(s0h.x + s0h.y) + float(s0h.z + s0h.w)));
            a1 += fma(d1, float(dot(q0, x1a) + dot(q1, x1b)), -m1 * (float(s1h.x + s1h.y) + float(s1h.z + s1h.w)));
            a2 += fma(d1, float(dot(q0, x2a) + dot(q1, x2b)), -m1 * (float(s2h.x + s2h.y) + float(s2h.z + s2h.w)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2);
        if (lane == 0) {
            store_hc_down_val(row, 0, a0 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 1, a1 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 2, a2 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

kernel void gemv_q4_K_hc_down_b4(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint  tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid * 4 + sgid;
    const bool valid = (row < p.ne1);
    const uint n_blocks = p.ne0 / QK_K;
    const uint hc_cnt = p.ne1 - low_rank;
    device const block_q4_K* w_row = valid ? (W + ulong(row) * n_blocks) : W;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint sxo = ib * 32u + il * 8u;
    const uint tid = sgid * 32 + lane;
    const uint lt = tid >> 5, li = (tid & 31) * 8;

    threadgroup half sX[4 * 256];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint sb = 0; sb < n_blocks; ++sb) {
        threadgroup half4* dx = reinterpret_cast<threadgroup half4*>(sX + lt * 256u + li);
        device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(lt) * p.ne0 + sb * 256u + li);
        dx[0] = half4(xv[0]); dx[1] = half4(xv[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            float d1, m1; half4 q0, q1;
            q4_K_unpack_q_pair(w_row + sb, ib, q_off, sh, d1, m1, q0, q1);
            half4 x0a = *reinterpret_cast<threadgroup half4*>(sX + sxo);
            half4 x0b = *reinterpret_cast<threadgroup half4*>(sX + sxo + 4);
            half4 x1a = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo);
            half4 x1b = *reinterpret_cast<threadgroup half4*>(sX + 256u + sxo + 4);
            half4 x2a = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo);
            half4 x2b = *reinterpret_cast<threadgroup half4*>(sX + 512u + sxo + 4);
            half4 x3a = *reinterpret_cast<threadgroup half4*>(sX + 768u + sxo);
            half4 x3b = *reinterpret_cast<threadgroup half4*>(sX + 768u + sxo + 4);
            half4 s0h = x0a + x0b, s1h = x1a + x1b, s2h = x2a + x2b, s3h = x3a + x3b;
            a0 += fma(d1, float(dot(q0, x0a) + dot(q1, x0b)), -m1 * (float(s0h.x + s0h.y) + float(s0h.z + s0h.w)));
            a1 += fma(d1, float(dot(q0, x1a) + dot(q1, x1b)), -m1 * (float(s1h.x + s1h.y) + float(s1h.z + s1h.w)));
            a2 += fma(d1, float(dot(q0, x2a) + dot(q1, x2b)), -m1 * (float(s2h.x + s2h.y) + float(s2h.z + s2h.w)));
            a3 += fma(d1, float(dot(q0, x3a) + dot(q1, x3b)), -m1 * (float(s3h.x + s3h.y) + float(s3h.z + s3h.w)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0) {
            store_hc_down_val(row, 0, a0 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 1, a1 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 2, a2 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
            store_hc_down_val(row, 3, a3 * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

kernel void gemv_q4_K_hc_down(
    device const block_q4_K* W          [[buffer(0)]],
    device const float*      X          [[buffer(1)]],
    device float*            lo_out     [[buffer(2)]],
    device float*            inject_out [[buffer(3)]],
    constant GemvParams&     p          [[buffer(4)]],
    constant uint&           low_rank   [[buffer(5)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  lane                          [[thread_index_in_simdgroup]],
    uint  sgid                          [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK_K;
    const uint hc_cnt = p.ne1 - low_rank;
    float acc[4];
    dot_q4_K_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);
    if (lane == 0) {
        for (uint b = 0; b < B; ++b) {
            store_hc_down_val(row, tok0 + b, acc[b] * p.scale, low_rank, hc_cnt, lo_out, inject_out);
        }
    }
}

// Fused Q4_K hc_up [256 -> 8192] + hc_pre_gated_mean (decode B = 1..4, 1 block_q4_K!)
kernel void gemv_q4_K_hc_up_pre_b1(
    device const block_q4_K* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint xo = ib * 32u + il * 8u;
    device const float4* xv = reinterpret_cast<device const float4*>(lo + xo);
    const half4 x0 = half4(xv[0]), x1 = half4(xv[1]);
    const float4 xs = xv[0] + xv[1];
    const float sx = (xs.x + xs.y) + (xs.z + xs.w);

    float acc = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        float g = simd_sum(q4_K_sb_dot_h4(W_up + ulong(s * hidden + d), ib, q_off, sh, x0, x1, sx));
        if (lane == 0) acc += xn[s * hidden + d] * sigmoid_f32(g);
    }
    if (lane == 0) mixed[d] = acc * 0.25f;
}

kernel void gemv_q4_K_hc_up_pre_b2(
    device const block_q4_K* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint xo = ib * 32u + il * 8u;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    const half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    const half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
    const float4 s0 = xv0[0] + xv0[1], s1 = xv1[0] + xv1[1];
    const float sx0 = (s0.x + s0.y) + (s0.z + s0.w);
    const float sx1 = (s1.x + s1.y) + (s1.z + s1.w);

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        float d1, m1; half4 q0, q1;
        q4_K_unpack_q_pair(W_up + ulong(s * hidden + d), ib, q_off, sh, d1, m1, q0, q1);
        float g0 = simd_sum(fma(d1, float(dot(q0, x0a) + dot(q1, x0b)), -m1 * sx0));
        float g1 = simd_sum(fma(d1, float(dot(q0, x1a) + dot(q1, x1b)), -m1 * sx1));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
        }
    }
    if (lane == 0) { mixed[d] = acc0 * 0.25f; mixed[hidden + d] = acc1 * 0.25f; }
}

kernel void gemv_q4_K_hc_up_pre_b3(
    device const block_q4_K* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint xo = ib * 32u + il * 8u;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    device const float4* xv2 = reinterpret_cast<device const float4*>(lo + 512u + xo);
    const half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    const half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
    const half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);
    const float4 s0 = xv0[0] + xv0[1], s1 = xv1[0] + xv1[1], s2 = xv2[0] + xv2[1];
    const float sx0 = (s0.x + s0.y) + (s0.z + s0.w);
    const float sx1 = (s1.x + s1.y) + (s1.z + s1.w);
    const float sx2 = (s2.x + s2.y) + (s2.z + s2.w);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        float d1, m1; half4 q0, q1;
        q4_K_unpack_q_pair(W_up + ulong(s * hidden + d), ib, q_off, sh, d1, m1, q0, q1);
        float g0 = simd_sum(fma(d1, float(dot(q0, x0a) + dot(q1, x0b)), -m1 * sx0));
        float g1 = simd_sum(fma(d1, float(dot(q0, x1a) + dot(q1, x1b)), -m1 * sx1));
        float g2 = simd_sum(fma(d1, float(dot(q0, x2a) + dot(q1, x2b)), -m1 * sx2));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
            acc2 += xn[8 * hidden + s * hidden + d] * sigmoid_f32(g2);
        }
    }
    if (lane == 0) { mixed[d] = acc0 * 0.25f; mixed[hidden + d] = acc1 * 0.25f; mixed[2 * hidden + d] = acc2 * 0.25f; }
}

kernel void gemv_q4_K_hc_up_pre_b4(
    device const block_q4_K* W_up  [[buffer(0)]],
    device const float*      lo    [[buffer(1)]],
    device const float*      xn    [[buffer(2)]],
    device float*            mixed [[buffer(3)]],
    constant uint&           hidden[[buffer(4)]],
    uint  tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint d = tgid * 4 + sgid;
    if (d >= hidden) return;
    const uint ib = lane >> 2, il = lane & 3;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = (ib >> 1) * 32u + il * 8u;
    const uint xo = ib * 32u + il * 8u;
    device const float4* xv0 = reinterpret_cast<device const float4*>(lo + xo);
    device const float4* xv1 = reinterpret_cast<device const float4*>(lo + 256u + xo);
    device const float4* xv2 = reinterpret_cast<device const float4*>(lo + 512u + xo);
    device const float4* xv3 = reinterpret_cast<device const float4*>(lo + 768u + xo);
    const half4 x0a = half4(xv0[0]), x0b = half4(xv0[1]);
    const half4 x1a = half4(xv1[0]), x1b = half4(xv1[1]);
    const half4 x2a = half4(xv2[0]), x2b = half4(xv2[1]);
    const half4 x3a = half4(xv3[0]), x3b = half4(xv3[1]);
    const float4 s0 = xv0[0] + xv0[1], s1 = xv1[0] + xv1[1], s2 = xv2[0] + xv2[1], s3 = xv3[0] + xv3[1];
    const float sx0 = (s0.x + s0.y) + (s0.z + s0.w);
    const float sx1 = (s1.x + s1.y) + (s1.z + s1.w);
    const float sx2 = (s2.x + s2.y) + (s2.z + s2.w);
    const float sx3 = (s3.x + s3.y) + (s3.z + s3.w);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        float d1, m1; half4 q0, q1;
        q4_K_unpack_q_pair(W_up + ulong(s * hidden + d), ib, q_off, sh, d1, m1, q0, q1);
        float g0 = simd_sum(fma(d1, float(dot(q0, x0a) + dot(q1, x0b)), -m1 * sx0));
        float g1 = simd_sum(fma(d1, float(dot(q0, x1a) + dot(q1, x1b)), -m1 * sx1));
        float g2 = simd_sum(fma(d1, float(dot(q0, x2a) + dot(q1, x2b)), -m1 * sx2));
        float g3 = simd_sum(fma(d1, float(dot(q0, x3a) + dot(q1, x3b)), -m1 * sx3));
        if (lane == 0) {
            acc0 += xn[s * hidden + d] * sigmoid_f32(g0);
            acc1 += xn[4 * hidden + s * hidden + d] * sigmoid_f32(g1);
            acc2 += xn[8 * hidden + s * hidden + d] * sigmoid_f32(g2);
            acc3 += xn[12 * hidden + s * hidden + d] * sigmoid_f32(g3);
        }
    }
    if (lane == 0) {
        mixed[d] = acc0 * 0.25f; mixed[hidden + d] = acc1 * 0.25f;
        mixed[2 * hidden + d] = acc2 * 0.25f; mixed[3 * hidden + d] = acc3 * 0.25f;
    }
}

// ============================================================================
// Apple M1 Pro Specialized BF16 GEMV Kernels (2 rows/SG, ple_key/ple_value!)
// ============================================================================
kernel void gemv_bf16_r2_b1(
    device const uint16_t* W       [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device float*          Y       [[buffer(2)]],
    constant GemvParams&   p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n4 = p.ne0 / 4u;
    device const packed_ushort4* w0 = reinterpret_cast<device const packed_ushort4*>(W + ulong(row0) * p.ne0);
    device const packed_ushort4* w1 = has_r1 ? reinterpret_cast<device const packed_ushort4*>(W + ulong(row0 + 1) * p.ne0) : w0;
    device const float4* xv = reinterpret_cast<device const float4*>(X);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 x = xv[i];
        ushort4 u0 = w0[i];
        float4 f0 = as_type<float4>(uint4(u0) << 16);
        a0 += dot(f0, x);
        if (has_r1) {
            ushort4 u1 = w1[i];
            float4 f1 = as_type<float4>(uint4(u1) << 16);
            a1 += dot(f1, x);
        }
    }
    a0 = simd_sum(a0);
    if (has_r1) a1 = simd_sum(a1);
    if (lane == 0) { Y[row0] = a0 * p.scale; if (has_r1) Y[row0 + 1] = a1 * p.scale; }
}

kernel void gemv_bf16_r2_b2(
    device const uint16_t* W       [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device float*          Y       [[buffer(2)]],
    constant GemvParams&   p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n4 = p.ne0 / 4u;
    device const packed_ushort4* w0 = reinterpret_cast<device const packed_ushort4*>(W + ulong(row0) * p.ne0);
    device const packed_ushort4* w1 = has_r1 ? reinterpret_cast<device const packed_ushort4*>(W + ulong(row0 + 1) * p.ne0) : w0;
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.ne0);

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 x0 = xv0[i], x1 = xv1[i];
        ushort4 u0 = w0[i]; float4 f0 = as_type<float4>(uint4(u0) << 16);
        a00 += dot(f0, x0); a01 += dot(f0, x1);
        if (has_r1) {
            ushort4 u1 = w1[i]; float4 f1 = as_type<float4>(uint4(u1) << 16);
            a10 += dot(f1, x0); a11 += dot(f1, x1);
        }
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    if (lane == 0) { Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11);
        if (lane == 0) { Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; }
    }
}

kernel void gemv_bf16_r2_b3(
    device const uint16_t* W       [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device float*          Y       [[buffer(2)]],
    constant GemvParams&   p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n4 = p.ne0 / 4u;
    device const packed_ushort4* w0 = reinterpret_cast<device const packed_ushort4*>(W + ulong(row0) * p.ne0);
    device const packed_ushort4* w1 = has_r1 ? reinterpret_cast<device const packed_ushort4*>(W + ulong(row0 + 1) * p.ne0) : w0;
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.ne0);
    device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.ne0);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 x0 = xv0[i], x1 = xv1[i], x2 = xv2[i];
        ushort4 u0 = w0[i]; float4 f0 = as_type<float4>(uint4(u0) << 16);
        a00 += dot(f0, x0); a01 += dot(f0, x1); a02 += dot(f0, x2);
        if (has_r1) {
            ushort4 u1 = w1[i]; float4 f1 = as_type<float4>(uint4(u1) << 16);
            a10 += dot(f1, x0); a11 += dot(f1, x1); a12 += dot(f1, x2);
        }
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
    if (lane == 0) { Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale; Y[ulong(2 * p.ne1) + row0] = a02 * p.scale; }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
        if (lane == 0) { Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale; Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale; }
    }
}

kernel void gemv_bf16_r2_b4(
    device const uint16_t* W       [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device float*          Y       [[buffer(2)]],
    constant GemvParams&   p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgid.x * 4 + sgid) * 2;
    if (row0 >= p.ne1) return;
    const bool has_r1 = (row0 + 1 < p.ne1);
    const uint n4 = p.ne0 / 4u;
    device const packed_ushort4* w0 = reinterpret_cast<device const packed_ushort4*>(W + ulong(row0) * p.ne0);
    device const packed_ushort4* w1 = has_r1 ? reinterpret_cast<device const packed_ushort4*>(W + ulong(row0 + 1) * p.ne0) : w0;
    device const float4* xv0 = reinterpret_cast<device const float4*>(X);
    device const float4* xv1 = reinterpret_cast<device const float4*>(X + p.ne0);
    device const float4* xv2 = reinterpret_cast<device const float4*>(X + 2 * p.ne0);
    device const float4* xv3 = reinterpret_cast<device const float4*>(X + 3 * p.ne0);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 x0 = xv0[i], x1 = xv1[i], x2 = xv2[i], x3 = xv3[i];
        ushort4 u0 = w0[i]; float4 f0 = as_type<float4>(uint4(u0) << 16);
        a00 += dot(f0, x0); a01 += dot(f0, x1); a02 += dot(f0, x2); a03 += dot(f0, x3);
        if (has_r1) {
            ushort4 u1 = w1[i]; float4 f1 = as_type<float4>(uint4(u1) << 16);
            a10 += dot(f1, x0); a11 += dot(f1, x1); a12 += dot(f1, x2); a13 += dot(f1, x3);
        }
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
    if (lane == 0) {
        Y[row0] = a00 * p.scale; Y[ulong(p.ne1) + row0] = a01 * p.scale;
        Y[ulong(2 * p.ne1) + row0] = a02 * p.scale; Y[ulong(3 * p.ne1) + row0] = a03 * p.scale;
    }
    if (has_r1) {
        a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
        if (lane == 0) {
            Y[row0 + 1] = a10 * p.scale; Y[ulong(p.ne1) + row0 + 1] = a11 * p.scale;
            Y[ulong(2 * p.ne1) + row0 + 1] = a12 * p.scale; Y[ulong(3 * p.ne1) + row0 + 1] = a13 * p.scale;
        }
    }
}

kernel void gemv_iq4_xs(
    device const block_iq4_xs* W   [[buffer(0)]],
    device const float*        X   [[buffer(1)]],
    device float*              Y   [[buffer(2)]],
    constant GemvParams&       p   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK_K;
    float acc[4];
    dot_iq4_xs_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);
    if (lane == 0) for (uint b = 0; b < B; ++b) Y[ulong(tok0 + b) * p.ne1 + row] = acc[b] * p.scale;
}

kernel void gemv_iq3_s(
    device const block_iq3_s* W    [[buffer(0)]],
    device const float*       X    [[buffer(1)]],
    device float*             Y    [[buffer(2)]],
    constant GemvParams&      p    [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    const uint n_blocks = p.ne0 / QK_K;
    float acc[4];
    dot_iq3_s_row_b4(W + ulong(row) * n_blocks, X + ulong(tok0) * p.ne0, n_blocks, p.ne0, B, lane, acc);
    if (lane == 0) for (uint b = 0; b < B; ++b) Y[ulong(tok0 + b) * p.ne1 + row] = acc[b] * p.scale;
}

kernel void gemv_bf16(
    device const uint16_t* W       [[buffer(0)]],
    device const float*    X       [[buffer(1)]],
    device float*          Y       [[buffer(2)]],
    constant GemvParams&   p       [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    device const packed_ushort4* w4 = reinterpret_cast<device const packed_ushort4*>(W + ulong(row) * p.ne0);
    const uint n4 = p.ne0 / 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < n4; i += 32) {
        ushort4 raw = w4[i];
        float4 wv = float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y),
                           bf16_to_f32(raw.z), bf16_to_f32(raw.w));
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(tok0 + b) * p.ne0);
            acc[b] += dot(wv, xv[i]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0) Y[ulong(tok0 + b) * p.ne1 + row] = s * p.scale;
    }
}

kernel void gemv_f32(
    device const float*  W         [[buffer(0)]],
    device const float*  X         [[buffer(1)]],
    device float*        Y         [[buffer(2)]],
    constant GemvParams& p         [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]],
    uint  sgid                     [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.x * 4 + sgid;
    const uint tok0 = tgid.y * 4;
    if (row >= p.ne1 || tok0 >= p.n_tok) return;
    const uint B = min(4u, p.n_tok - tok0);
    device const float4* w4 = reinterpret_cast<device const float4*>(W + ulong(row) * p.ne0);
    const uint n4 = p.ne0 / 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < n4; i += 32) {
        float4 wv = w4[i];
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(X + ulong(tok0 + b) * p.ne0);
            acc[b] += dot(wv, xv[i]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0) Y[ulong(tok0 + b) * p.ne1 + row] = s * p.scale;
    }
}
