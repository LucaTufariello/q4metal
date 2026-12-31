#pragma once

#include "q4metal/gguf.hpp"

#include <cstddef>
#include <cstdint>

namespace q4metal {

// Exact GGML quantization block sizes and packed memory layouts.
constexpr int QK4_0 = 32;
constexpr int QK8_0 = 32;
constexpr int QK_K  = 256;

#pragma pack(push, 1)

struct BlockQ4_0 {
    uint16_t d;                  // fp16 scale
    uint8_t  qs[QK4_0 / 2];      // 16 bytes -> 32 4-bit nibbles
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ8_0 {
    uint16_t d;                  // fp16 scale
    int8_t   qs[QK8_0];          // 32 signed 8-bit quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockIQ4_NL {
    uint16_t d;                  // fp16 scale
    uint8_t  qs[QK4_0 / 2];      // 16 bytes -> 32 4-bit non-linear indices
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL must be 18 bytes");

struct BlockQ6_K {
    uint8_t  ql[QK_K / 2];       // 128 bytes: lower 4 bits of quants
    uint8_t  qh[QK_K / 4];       // 64 bytes: upper 2 bits of quants
    int8_t   scales[QK_K / 16];  // 16 bytes: signed 8-bit sub-block scales
    uint16_t d;                  // fp16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

struct BlockQ4_K {
    uint16_t d;                  // fp16 super-block scale
    uint16_t dmin;               // fp16 super-block min
    uint8_t  scales[12];         // 6-bit packed scales and mins for 8 sub-blocks
    uint8_t  qs[QK_K / 2];       // 128 bytes -> 256 4-bit quants
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockIQ4_XS {
    uint16_t d;                  // fp16 super-block scale
    uint16_t scales_h;           // high 2 bits of 8 6-bit sub-block scales
    uint8_t  scales_l[QK_K / 64];// low 4 bits of 8 6-bit sub-block scales (4 bytes)
    uint8_t  qs[QK_K / 2];       // 128 bytes -> 256 4-bit non-linear indices
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");

struct BlockIQ3_S {
    uint16_t d;                  // fp16 super-block scale
    uint8_t  qs[QK_K / 4];       // 64 bytes: low 8 bits of 64 9-bit grid indices
    uint8_t  qh[QK_K / 32];      // 8 bytes: high 1 bit of 64 9-bit grid indices
    uint8_t  signs[QK_K / 8];    // 32 bytes: 256 sign bits
    uint8_t  scales[QK_K / 64];  // 4 bytes: 8 4-bit sub-block scales
};
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S must be 110 bytes");

#pragma pack(pop)

// Exact GGML lookup tables (shared by CPU reference and Metal constant buffers)
extern const int8_t   kValuesIQ4NL[16];
extern const uint32_t kIQ3SGrid[512];

// Exact IEEE-754 half & bfloat16 conversions
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t b);

// Bit-exact row dequantizers matching GGML
void dequantize_row_f16(const uint16_t* src, float* dst, int64_t n);
void dequantize_row_bf16(const uint16_t* src, float* dst, int64_t n);
void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, int64_t n);
void dequantize_row_iq4_nl(const BlockIQ4_NL* src, float* dst, int64_t n);
void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, int64_t n);
void dequantize_row_q4_K(const BlockQ4_K* src, float* dst, int64_t n);
void dequantize_row_q6_K(const BlockQ6_K* src, float* dst, int64_t n);
void dequantize_row_iq4_xs(const BlockIQ4_XS* src, float* dst, int64_t n);
void dequantize_row_iq3_s(const BlockIQ3_S* src, float* dst, int64_t n);

bool dequantize_row(GgmlType type, const void* src, float* dst, int64_t n);

}  // namespace q4metal
