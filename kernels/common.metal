#ifndef Q4METAL_COMMON_METAL
#define Q4METAL_COMMON_METAL

#include <metal_stdlib>
using namespace metal;

// Exact GGML quantization block sizes and packed layouts matching q4metal/quant.hpp
constant constexpr int QK4_0 = 32;
constant constexpr int QK8_0 = 32;
constant constexpr int QK_K  = 256;

struct block_q4_0 {
    half    d;
    uint8_t qs[QK4_0 / 2];
};

struct block_q8_0 {
    half   d;
    int8_t qs[QK8_0];
};

struct block_iq4_nl {
    half    d;
    uint8_t qs[QK4_0 / 2];
};

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t  scales[QK_K / 16];
    half    d;
};

struct block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
};

struct block_iq4_xs {
    half     d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};

struct block_iq3_s {
    half    d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};

constant int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

constant uint32_t kIQ3SGrid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

inline float bf16_to_f32(uint16_t b) {
    return as_type<float>(uint32_t(b) << 16);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline void get_scale_min_k4(uint j, device const uint8_t* q, thread uint8_t& d, thread uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline void get_scale_min_k4_u3(uint j, uint3 s3, thread uint8_t& d, thread uint8_t& m) {
    if (j < 4u) {
        d = (s3.x >> (j * 8u)) & 63u;
        m = (s3.y >> (j * 8u)) & 63u;
    } else {
        uint jj = j - 4u;
        uint b_hi = (s3.z >> (jj * 8u)) & 0xFFu;
        uint b_lo = (s3.x >> (jj * 8u)) & 0xFFu;
        uint b_mi = (s3.y >> (jj * 8u)) & 0xFFu;
        d = (b_hi & 0xFu) | ((b_lo >> 6) << 4);
        m = (b_hi >> 4)   | ((b_mi >> 6) << 4);
    }
}

// ============================================================================
// Reusable 32-thread SIMDgroup dot-product primitives (exact GGML layouts)
// Each SIMDgroup computes dot(weight_row[0..ne0-1], x[0..ne0-1]) for 1..4 tokens!
// ============================================================================

// Q8_0: 32 elems/block (34 bytes, 2-byte aligned).
// M1 Pro coalesced layout: 4 threads per block (8 blocks/iter across 32 lanes).
// Each thread reads 8 contiguous int8 weights via 4 aligned 16-bit loads into registers ONCE,
// then dots against ALL B <= 4 tokens!
inline void unpack_q8_8(device const int8_t* p, thread float4& w0, thread float4& w1) {
    device const ushort* s = reinterpret_cast<device const ushort*>(p);
    ushort s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3];
    w0 = float4(
        float(int8_t(s0 & 0xFFu)), float(int8_t(s0 >> 8)),
        float(int8_t(s1 & 0xFFu)), float(int8_t(s1 >> 8))
    );
    w1 = float4(
        float(int8_t(s2 & 0xFFu)), float(int8_t(s2 >> 8)),
        float(int8_t(s3 & 0xFFu)), float(int8_t(s3 >> 8))
    );
}

inline void dot_q8_0_row_b4(
    device const block_q8_0* row_blocks,
    device const float* x_base,
    uint n_blocks,
    uint x_stride,
    uint B,
    uint lane,
    thread float acc[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const uint blk0 = lane >> 2;          // 0..7
    const uint sub  = (lane & 3) * 8;     // 0, 8, 16, 24

    for (uint ib = blk0; ib < n_blocks; ib += 8) {
        device const block_q8_0* blk = row_blocks + ib;
        const float d = float(blk->d);
        float4 w0, w1;
        unpack_q8_8(blk->qs + sub, w0, w1);
        const uint x_off = ib * 32 + sub;

        if (B == 1) {
            device const float4* xv = reinterpret_cast<device const float4*>(x_base + x_off);
            acc[0] = fma(d, dot(w0, xv[0]) + dot(w1, xv[1]), acc[0]);
        } else {
            for (uint b = 0; b < B; ++b) {
                device const float4* xv = reinterpret_cast<device const float4*>(x_base + b * x_stride + x_off);
                acc[b] = fma(d, dot(w0, xv[0]) + dot(w1, xv[1]), acc[b]);
            }
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]);
    }
}

// Q4_K: 256 elems/super-block. Exact 32-lane mapping:
//   ib = lane >> 2 (0..7: 8 sub-blocks of 32 elems)
//   il = lane & 3  (0..3: 8 elems per lane inside sub-block ib)
// block_q4_K is 144 bytes (16-byte aligned) and qs is at +16 -> uint2/uint4 aligned!
inline void unpack_q4_K_16_half(
    device const block_q4_K* blk,
    half d1, half m1,
    uint ib, uint a_half,
    threadgroup half4* dst) {
    const uint4 qv = *reinterpret_cast<device const uint4*>(
        blk->qs + (ib >> 1) * 32u + a_half * 16u);
    const uint sh = (ib & 1u) ? 4u : 0u;
    dst[0] = fma(half4(as_type<uchar4>((qv.x >> sh) & 0x0F0F0F0Fu)), d1, -m1);
    dst[1] = fma(half4(as_type<uchar4>((qv.y >> sh) & 0x0F0F0F0Fu)), d1, -m1);
    dst[2] = fma(half4(as_type<uchar4>((qv.z >> sh) & 0x0F0F0F0Fu)), d1, -m1);
    dst[3] = fma(half4(as_type<uchar4>((qv.w >> sh) & 0x0F0F0F0Fu)), d1, -m1);
}

inline void dot_q4_K_row_b4(
    device const block_q4_K* row_blocks,
    device const float* x_base,
    uint n_blocks,
    uint x_stride,
    uint B,
    uint lane,
    thread float acc[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const uint ib = lane >> 2;        // 0..7
    const uint il = lane & 3;         // 0..3
    const uint pair_idx = ib >> 1;    // 0..3 (which 64-elem chunk)
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint q_off = pair_idx * 32u + il * 8u;
    const uint elem_off = ib * 32u + il * 8u;

    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_q4_K* blk = row_blocks + b_idx;
        uint8_t sc, m;
        get_scale_min_k4(ib, blk->scales, sc, m);
        const float d1 = float(blk->d) * float(sc);
        const float m1 = float(blk->dmin) * float(m);

        const uint2 q64 = *reinterpret_cast<device const uint2*>(blk->qs + q_off);
        const float4 q0 = float4((q64.x >> sh) & 0xFu, (q64.x >> (sh + 8u)) & 0xFu,
                                 (q64.x >> (sh + 16u)) & 0xFu, (q64.x >> (sh + 24u)) & 0xFu);
        const float4 q1 = float4((q64.y >> sh) & 0xFu, (q64.y >> (sh + 8u)) & 0xFu,
                                 (q64.y >> (sh + 16u)) & 0xFu, (q64.y >> (sh + 24u)) & 0xFu);

        const uint x_off = b_idx * 256u + elem_off;
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(x_base + b * x_stride + x_off);
            const float4 x0 = xv[0];
            const float4 x1 = xv[1];
            const float4 xs = x0 + x1;
            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
            acc[b] = fma(d1, dot(q0, x0) + dot(q1, x1), fma(-m1, sx, acc[b]));
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]);
    }
}

// Q6_K: 256 elems/super-block (210 bytes -> 2-byte aligned, NEVER uint*/uint4* aligned!).
// Coalesced 32-lane mapping: lane handles elements l, l+32, l+64, l+96 in each 128-elem half.
inline void dot_q6_K_row_b4(
    device const block_q6_K* row_blocks,
    device const float* x_base,
    uint n_blocks,
    uint x_stride,
    uint B,
    uint lane,
    thread float acc[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const uint is = lane >> 4;  // 0 or 1

    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_q6_K* blk = row_blocks + b_idx;
        const float d = float(blk->d);
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            device const uint8_t* ql = blk->ql + h * 64u;
            device const uint8_t* qh = blk->qh + h * 32u;
            device const int8_t*  sc = blk->scales + h * 8u;
            const uint ql0 = uint(ql[lane]);
            const uint ql1 = uint(ql[lane + 32u]);
            const uint qhv = uint(qh[lane]);
            const float w0 = (d * float(sc[is + 0u])) * float(int((ql0 & 0xFu) | (((qhv >> 0u) & 3u) << 4)) - 32);
            const float w1 = (d * float(sc[is + 2u])) * float(int((ql1 & 0xFu) | (((qhv >> 2u) & 3u) << 4)) - 32);
            const float w2 = (d * float(sc[is + 4u])) * float(int((ql0 >>  4) | (((qhv >> 4u) & 3u) << 4)) - 32);
            const float w3 = (d * float(sc[is + 6u])) * float(int((ql1 >>  4) | (((qhv >> 6u) & 3u) << 4)) - 32);
            const uint x_off = b_idx * 256u + h * 128u + lane;
            for (uint b = 0; b < B; ++b) {
                device const float* xb = x_base + b * x_stride + x_off;
                acc[b] = fma(w0, xb[0], fma(w1, xb[32], fma(w2, xb[64], fma(w3, xb[96], acc[b]))));
            }
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]);
    }
}

// IQ4_XS: 256 elems/super-block. Exact 32-lane mapping:
//   ib = lane >> 2 (0..7: 8 sub-blocks of 32 elems)
//   il = lane & 3  (0..3: 4 bytes -> 4 low-half elems [il*4..+3] and 4 high-half elems [16+il*4..+3])
inline void dot_iq4_xs_row_b4(
    device const block_iq4_xs* row_blocks,
    device const float* x_base,
    uint n_blocks,
    uint x_stride,
    uint B,
    uint lane,
    thread float acc[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const uint ib = lane >> 2;
    const uint il = lane & 3;
    const uint q_off = ib * 16 + il * 4;
    const uint lo_off = ib * 32 + il * 4;
    const uint hi_off = ib * 32 + 16 + il * 4;

    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_iq4_xs* blk = row_blocks + b_idx;
        const int ls = ((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) |
                       (((blk->scales_h >> (2 * ib)) & 3) << 4);
        const float dl = float(blk->d) * float(ls - 32);

        device const uint8_t* qp = blk->qs + q_off;
        float4 w_lo = float4(
            kValuesIQ4NL[qp[0] & 0xF],
            kValuesIQ4NL[qp[1] & 0xF],
            kValuesIQ4NL[qp[2] & 0xF],
            kValuesIQ4NL[qp[3] & 0xF]
        );
        float4 w_hi = float4(
            kValuesIQ4NL[qp[0] >> 4],
            kValuesIQ4NL[qp[1] >> 4],
            kValuesIQ4NL[qp[2] >> 4],
            kValuesIQ4NL[qp[3] >> 4]
        );

        const uint base_x = b_idx * 256;
        for (uint b = 0; b < B; ++b) {
            device const float* xb = x_base + b * x_stride + base_x;
            float4 x_lo = *reinterpret_cast<device const float4*>(xb + lo_off);
            float4 x_hi = *reinterpret_cast<device const float4*>(xb + hi_off);
            acc[b] = fma(dl, dot(w_lo, x_lo) + dot(w_hi, x_hi), acc[b]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]);
    }
}

// IQ3_S: 256 elems/super-block. Exact 32-lane mapping:
//   ib = lane >> 2 (0..7: 8 sub-blocks of 32 elems)
//   il = lane & 3  (0..3: 2 grid lookups + 1 sign byte = 8 contiguous elems!)
inline void dot_iq3_s_row_b4(
    device const block_iq3_s* row_blocks,
    device const float* x_base,
    uint n_blocks,
    uint x_stride,
    uint B,
    uint lane,
    thread float acc[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const uint ib = lane >> 2;
    const uint il = lane & 3;
    const uint elem_off = ib * 32 + il * 8;
    const uint shift0 = 8 - 2 * il;
    const uint shift1 = 7 - 2 * il;

    for (uint b_idx = 0; b_idx < n_blocks; ++b_idx) {
        device const block_iq3_s* blk = row_blocks + b_idx;
        const uint8_t sc_byte = blk->scales[ib >> 1];
        const uint sc_nib = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xF);
        const float db = float(blk->d) * float(1 + 2 * sc_nib);

        const uint8_t qh_b = blk->qh[ib];
        const uint idx0 = uint(blk->qs[ib * 8 + 2 * il + 0]) | ((uint(qh_b) << shift0) & 256u);
        const uint idx1 = uint(blk->qs[ib * 8 + 2 * il + 1]) | ((uint(qh_b) << shift1) & 256u);
        const uint32_t g0 = kIQ3SGrid[idx0];
        const uint32_t g1 = kIQ3SGrid[idx1];
        const uint8_t s = blk->signs[ib * 4 + il];

        float4 w0 = float4(
            float((g0 >>  0) & 0xFFu) * ((s & 0x01u) ? -1.0f : 1.0f),
            float((g0 >>  8) & 0xFFu) * ((s & 0x02u) ? -1.0f : 1.0f),
            float((g0 >> 16) & 0xFFu) * ((s & 0x04u) ? -1.0f : 1.0f),
            float((g0 >> 24) & 0xFFu) * ((s & 0x08u) ? -1.0f : 1.0f)
        );
        float4 w1 = float4(
            float((g1 >>  0) & 0xFFu) * ((s & 0x10u) ? -1.0f : 1.0f),
            float((g1 >>  8) & 0xFFu) * ((s & 0x20u) ? -1.0f : 1.0f),
            float((g1 >> 16) & 0xFFu) * ((s & 0x40u) ? -1.0f : 1.0f),
            float((g1 >> 24) & 0xFFu) * ((s & 0x80u) ? -1.0f : 1.0f)
        );

        const uint x_off = b_idx * 256 + elem_off;
        for (uint b = 0; b < B; ++b) {
            device const float4* xv = reinterpret_cast<device const float4*>(x_base + b * x_stride + x_off);
            acc[b] = fma(db, dot(w0, xv[0]) + dot(w1, xv[1]), acc[b]);
        }
    }
    for (uint b = 0; b < B; ++b) {
        acc[b] = simd_sum(acc[b]);
    }
}

#endif  // Q4METAL_COMMON_METAL
