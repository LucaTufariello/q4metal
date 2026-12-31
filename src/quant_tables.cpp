#include "q4metal/quant.hpp"

#include <cstring>

namespace q4metal {

const int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

const uint32_t kIQ3SGrid[512] = {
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

float fp16_to_fp32(uint16_t h) {
    // Hardware-accelerated FP16 conversion on Apple Silicon (clang __fp16 / _Float16)
    _Float16 f16;
    std::memcpy(&f16, &h, sizeof(f16));
    return static_cast<float>(f16);
}

uint16_t fp32_to_fp16(float f) {
    _Float16 f16 = static_cast<_Float16>(f);
    uint16_t h;
    std::memcpy(&h, &f16, sizeof(h));
    return h;
}

float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void dequantize_row_f16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

void dequantize_row_bf16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = bf16_to_fp32(src[i]);
    }
}

void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, int64_t n) {
    const int64_t nb = n / QK4_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        float* y = dst + i * QK4_0;
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const int x0 = (src[i].qs[j] & 0x0F) - 8;
            const int x1 = (src[i].qs[j] >> 4) - 8;
            y[j]              = static_cast<float>(x0) * d;
            y[j + QK4_0 / 2]  = static_cast<float>(x1) * d;
        }
    }
}

void dequantize_row_iq4_nl(const BlockIQ4_NL* src, float* dst, int64_t n) {
    const int64_t nb = n / QK4_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        float* y = dst + i * QK4_0;
        for (int j = 0; j < QK4_0 / 2; ++j) {
            y[j]             = d * static_cast<float>(kValuesIQ4NL[src[i].qs[j] & 0x0F]);
            y[j + QK4_0 / 2] = d * static_cast<float>(kValuesIQ4NL[src[i].qs[j] >> 4]);
        }
    }
}

void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, int64_t n) {
    const int64_t nb = n / QK8_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        float* y = dst + i * QK8_0;
        for (int j = 0; j < QK8_0; ++j) {
            y[j] = static_cast<float>(src[i].qs[j]) * d;
        }
    }
}

namespace {
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}
}  // namespace

void dequantize_row_q4_K(const BlockQ4_K* src, float* dst, int64_t n) {
    const int64_t nb = n / QK_K;
    float* y = dst;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = src[i].qs;
        const float d = fp16_to_fp32(src[i].d);
        const float min = fp16_to_fp32(src[i].dmin);

        int is = 0;
        uint8_t sc = 0, m = 0;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, src[i].scales, sc, m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, src[i].scales, sc, m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequantize_row_q6_K(const BlockQ6_K* src, float* dst, int64_t n) {
    const int64_t nb = n / QK_K;
    float* y = dst;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* ql = src[i].ql;
        const uint8_t* qh = src[i].qh;
        const int8_t*  sc = src[i].scales;

        for (int n_half = 0; n_half < QK_K; n_half += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequantize_row_iq4_xs(const BlockIQ4_XS* src, float* dst, int64_t n) {
    const int64_t nb = n / QK_K;
    float* y = dst;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* q = src[i].qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int ls = ((src[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((src[i].scales_h >> (2 * ib)) & 3) << 4);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j]      = dl * static_cast<float>(kValuesIQ4NL[q[j] & 0xF]);
                y[j + 16] = dl * static_cast<float>(kValuesIQ4NL[q[j] >> 4]);
            }
            y += 32;
            q += 16;
        }
    }
}

void dequantize_row_iq3_s(const BlockIQ3_S* src, float* dst, int64_t n) {
    const int64_t nb = n / QK_K;
    float* y = dst;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(src[i].d);
        const uint8_t* qs = src[i].qs;
        const uint8_t* qh = src[i].qh;
        const uint8_t* signs = src[i].signs;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * static_cast<float>(1 + 2 * (src[i].scales[ib32 / 2] & 0xF));
            const float db2 = d * static_cast<float>(1 + 2 * (src[i].scales[ib32 / 2] >> 4));

            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((qh[ib32] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((qh[ib32] << (7 - 2 * l)) & 256)];
                const uint8_t s = signs[l];
                for (int j = 0; j < 4; ++j) {
                    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                    const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                    y[8 * l + j + 0] = db1 * ((s & (1u << (j + 0))) ? -v1 : v1);
                    y[8 * l + j + 4] = db1 * ((s & (1u << (j + 4))) ? -v2 : v2);
                }
            }
            y += 32;
            qs += 8;
            signs += 4;

            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((qh[ib32 + 1] << (8 - 2 * l)) & 256)];
                const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((qh[ib32 + 1] << (7 - 2 * l)) & 256)];
                const uint8_t s = signs[l];
                for (int j = 0; j < 4; ++j) {
                    const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFF);
                    const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFF);
                    y[8 * l + j + 0] = db2 * ((s & (1u << (j + 0))) ? -v1 : v1);
                    y[8 * l + j + 4] = db2 * ((s & (1u << (j + 4))) ? -v2 : v2);
                }
            }
            y += 32;
            qs += 8;
            signs += 4;
        }
    }
}

bool dequantize_row(GgmlType type, const void* src, float* dst, int64_t n) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
            return true;
        case GgmlType::F16:
            dequantize_row_f16(static_cast<const uint16_t*>(src), dst, n);
            return true;
        case GgmlType::BF16:
            dequantize_row_bf16(static_cast<const uint16_t*>(src), dst, n);
            return true;
        case GgmlType::Q4_0:
            dequantize_row_q4_0(static_cast<const BlockQ4_0*>(src), dst, n);
            return true;
        case GgmlType::IQ4_NL:
            dequantize_row_iq4_nl(static_cast<const BlockIQ4_NL*>(src), dst, n);
            return true;
        case GgmlType::Q8_0:
            dequantize_row_q8_0(static_cast<const BlockQ8_0*>(src), dst, n);
            return true;
        case GgmlType::Q4_K:
            dequantize_row_q4_K(static_cast<const BlockQ4_K*>(src), dst, n);
            return true;
        case GgmlType::Q6_K:
            dequantize_row_q6_K(static_cast<const BlockQ6_K*>(src), dst, n);
            return true;
        case GgmlType::IQ4_XS:
            dequantize_row_iq4_xs(static_cast<const BlockIQ4_XS*>(src), dst, n);
            return true;
        case GgmlType::IQ3_S:
            dequantize_row_iq3_s(static_cast<const BlockIQ3_S*>(src), dst, n);
            return true;
        default:
            return false;
    }
}

}  // namespace q4metal
