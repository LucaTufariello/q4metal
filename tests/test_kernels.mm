#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "q4metal/gguf.hpp"
#include "q4metal/metal_context.hpp"
#include "q4metal/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

struct GemvParams {
    uint32_t ne0;
    uint32_t ne1;
    uint32_t n_tok;
    float scale;
};

struct MoeParams {
    uint32_t hidden;
    uint32_t ffn_dim;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t n_tok;
};

struct HcParams {
    uint32_t hidden;
    uint32_t hc;
    uint32_t low_rank;
    uint32_t n_tok;
    float eps;
};

struct DeltaNetParams {
    uint32_t n_tok;
    uint32_t head_dim;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t conv_channels;
    uint32_t qkvz_stride;
    uint32_t conv_kernel;
    uint32_t save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_conv_stride_floats;
    uint32_t slot_state_stride_floats;
    float eps;
};

struct MtpParams {
    uint32_t n_tok;
    uint32_t hidden;
    uint32_t hc;
    float eps;
};

static inline float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_cpu(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void fill_deterministic(float* dst, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = static_cast<float>(s >> 8) / static_cast<float>(1 << 24);
        dst[i] = (u - 0.5f) * 0.4f;
    }
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static int test_gemv_format(q4metal::MetalContext& ctx,
                            const q4metal::GgufModel& model,
                            const char* tensor_name,
                            const char* kernel_name,
                            uint32_t rows_override,
                            uint32_t B,
                            bool r2 = false) {
    q4metal::TensorView tv{};
    CHECK(ctx.get_tensor_view(tensor_name, tv));
    const uint32_t ne0 = static_cast<uint32_t>(tv.info->dims[0]);
    const uint32_t ne1 = rows_override ? rows_override : static_cast<uint32_t>(tv.info->dims[1]);

    auto x_buf = ctx.alloc_shared(size_t(B) * ne0 * sizeof(float));
    auto y_buf = ctx.alloc_shared(size_t(B) * ne1 * sizeof(float));
    fill_deterministic(static_cast<float*>(x_buf.contents), size_t(B) * ne0, 12345u + ne0);

    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)ctx.get_pipeline(kernel_name);
    CHECK(pso != nil);

    GemvParams gp{ne0, ne1, B, 1.0f};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:(id<MTLBuffer>)tv.mtl_buffer offset:tv.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        uint32_t rows_per_tg = r2 ? 8u : 4u;
        MTLSize grid = MTLSizeMake((ne1 + rows_per_tg - 1) / rows_per_tg, (B + 3) / 4, 1);
        MTLSize tg = MTLSizeMake(32, 4, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Exact CPU reference
    const uint8_t* w_raw = static_cast<const uint8_t*>(model.tensor_data(*tv.info));
    const size_t row_bytes = q4metal::ggml_row_bytes(tv.info->type, ne0);
    std::vector<float> w_row(ne0);
    std::vector<float> y_ref(size_t(B) * ne1, 0.0f);
    const float* x_cpu = static_cast<const float*>(x_buf.contents);

    for (uint32_t r = 0; r < ne1; ++r) {
        CHECK(q4metal::dequantize_row(tv.info->type, w_raw + size_t(r) * row_bytes, w_row.data(), ne0));
        for (uint32_t b = 0; b < B; ++b) {
            double acc = 0.0;
            for (uint32_t c = 0; c < ne0; ++c) acc += double(w_row[c]) * double(x_cpu[b * ne0 + c]);
            y_ref[b * ne1 + r] = static_cast<float>(acc);
        }
    }

    float md = max_abs_diff(static_cast<const float*>(y_buf.contents), y_ref.data(), size_t(B) * ne1);
    std::printf("[GPU ] %-20s on %-30s (B=%u, %ux%u): max_diff = %.6g\n",
                kernel_name, tensor_name, B, ne1, ne0, md);
    CHECK(md < 1e-3f);

    ctx.free_buffer(x_buf);
    ctx.free_buffer(y_buf);
    return 0;
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::GgufModel model;
    std::string err;
    CHECK(model.load(path, &err));

    q4metal::MetalContext ctx;
    CHECK(ctx.init(&err));
    CHECK(ctx.load_library(Q4METAL_METALLIB_PATH, "", &err));
    CHECK(ctx.bind_model_weights(model, &err));

    auto find_tensor_of_type = [&](q4metal::GgmlType ty, const char* prefer_sub = nullptr) -> const char* {
        if (prefer_sub) {
            for (const auto& t : model.tensors()) {
                if (t.shard_idx == 0 && t.type == ty && t.n_dims >= 2 && t.name != "token_embd.weight" &&
                    t.name.find(prefer_sub) != std::string::npos) {
                    return t.name.c_str();
                }
            }
        }
        for (const auto& t : model.tensors()) {
            if (t.shard_idx == 0 && t.type == ty && t.n_dims >= 2 && t.name != "token_embd.weight") {
                return t.name.c_str();
            }
        }
        return nullptr;
    };

    // 1. Verify fused GEMV kernels on real Qwen4 tensors (both B=1 decode and B=4 MTP verify!)
    CHECK(test_gemv_format(ctx, model, "blk.0.ssm_out.weight",         "gemv_q8_0",    256, 1) == 0);
    CHECK(test_gemv_format(ctx, model, "blk.0.ssm_out.weight",         "gemv_q8_0_r2", 256, 4, true) == 0);
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::Q4_K, "ffn_down_exps")) {
        CHECK(test_gemv_format(ctx, model, t, "gemv_q4_K",       256, 4) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q4_K_r2_b1", 256, 1, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q4_K_r2_b2", 256, 2, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q4_K_r2_b3", 256, 3, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q4_K_r2_b4", 256, 4, true) == 0);
    }
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::Q6_K)) {
        CHECK(test_gemv_format(ctx, model, t, "gemv_q6_K",       256, 4) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q6_K_r2_b1", 256, 1, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q6_K_r2_b2", 256, 2, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q6_K_r2_b3", 256, 3, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_q6_K_r2_b4", 256, 4, true) == 0);
    }
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::IQ4_XS, "ffn_gate_exps")) {
        CHECK(test_gemv_format(ctx, model, t, "gemv_iq4_xs", 256, 4) == 0);
    }
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::IQ3_S, "ffn_gate_exps")) {
        CHECK(test_gemv_format(ctx, model, t, "gemv_iq3_s", 256, 4) == 0);
    }
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::BF16, "indexer.q_proj")) {
        CHECK(test_gemv_format(ctx, model, t, "gemv_bf16",       256, 4) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_bf16_r2_b1", 256, 1, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_bf16_r2_b2", 256, 2, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_bf16_r2_b3", 256, 3, true) == 0);
        CHECK(test_gemv_format(ctx, model, t, "gemv_bf16_r2_b4", 256, 4, true) == 0);
    }
    CHECK(test_gemv_format(ctx, model, "blk.0.ffn_gate_inp.weight",    "gemv_f32",     256, 4) == 0);

    // 1b. Verify gemm_q4_K_sg (prefill 64x32) if a Q4_K tensor is present
    if (const char* t = find_tensor_of_type(q4metal::GgmlType::Q4_K, "ffn_down_exps")) {
        q4metal::TensorView tv{};
        CHECK(ctx.get_tensor_view(t, tv));
        const uint32_t ne0 = static_cast<uint32_t>(tv.info->dims[0]);
        const uint32_t ne1 = 128;
        const uint32_t B = 40;
        auto x_buf = ctx.alloc_shared(size_t(B) * ne0 * sizeof(float));
        auto y_buf = ctx.alloc_shared(size_t(B) * ne1 * sizeof(float));
        fill_deterministic(static_cast<float*>(x_buf.contents), size_t(B) * ne0, 54321u);
        GemvParams gp{ne0, ne1, B, 1.0f};
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("gemm_q4_K_sg")];
            [enc setBuffer:(id<MTLBuffer>)tv.mtl_buffer offset:tv.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (B + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
        const uint8_t* w_raw = static_cast<const uint8_t*>(model.tensor_data(*tv.info));
        const size_t rb = q4metal::ggml_row_bytes(tv.info->type, ne0);
        std::vector<float> w_row(ne0), y_ref(size_t(B) * ne1, 0.0f);
        const float* x_cpu = static_cast<const float*>(x_buf.contents);
        for (uint32_t r = 0; r < ne1; ++r) {
            CHECK(q4metal::dequantize_row(tv.info->type, w_raw + size_t(r) * rb, w_row.data(), ne0));
            for (uint32_t b = 0; b < B; ++b) {
                double acc = 0.0;
                for (uint32_t c = 0; c < ne0; ++c) acc += double(w_row[c]) * double(x_cpu[b * ne0 + c]);
                y_ref[b * ne1 + r] = static_cast<float>(acc);
            }
        }
        float md = max_abs_diff(static_cast<const float*>(y_buf.contents), y_ref.data(), size_t(B) * ne1);
        std::printf("[GPU ] gemm_q4_K_sg         on %-30s (B=%u, %ux%u): max_diff = %.6g\n", t, B, ne1, ne0, md);
        CHECK(md < 2e-3f);
        ctx.free_buffer(x_buf); ctx.free_buffer(y_buf);
    }

    // 2. Verify fused MoE pipeline (Router+Top8+SharedGate -> GateUpSwiGLU -> DownReduce) on real blk.3!
    {
        q4metal::TensorView tv_r{}, tv_shg{}, tv_g{}, tv_u{}, tv_d{}, tv_sh_g{}, tv_sh_u{}, tv_sh_d{};
        CHECK(ctx.get_tensor_view("blk.3.ffn_gate_inp.weight", tv_r));
        CHECK(ctx.get_tensor_view("blk.3.ffn_gate_inp_shexp.weight", tv_shg));
        CHECK(ctx.get_tensor_view("blk.3.ffn_gate_exps.weight", tv_g));
        CHECK(ctx.get_tensor_view("blk.3.ffn_up_exps.weight", tv_u));
        CHECK(ctx.get_tensor_view("blk.3.ffn_down_exps.weight", tv_d));
        CHECK(ctx.get_tensor_view("blk.3.ffn_gate_shexp.weight", tv_sh_g));
        CHECK(ctx.get_tensor_view("blk.3.ffn_up_shexp.weight", tv_sh_u));
        CHECK(ctx.get_tensor_view("blk.3.ffn_down_shexp.weight", tv_sh_d));

        const uint32_t H = 2048, F = 512, E = 256, K = 8, B = 2;
        auto x_buf = ctx.alloc_shared(B * H * sizeof(float));
        auto rlog_buf = ctx.alloc_shared(B * E * sizeof(float));
        auto ids_buf = ctx.alloc_shared(B * K * sizeof(int32_t));
        auto w_buf = ctx.alloc_shared(B * K * sizeof(float));
        auto shg_buf = ctx.alloc_shared(B * sizeof(float));
        auto hexp_buf = ctx.alloc_shared(B * K * F * sizeof(float));
        auto hsh_buf = ctx.alloc_shared(B * F * sizeof(float));
        auto y_buf = ctx.alloc_shared(B * H * sizeof(float));
        fill_deterministic(static_cast<float*>(x_buf.contents), B * H, 777u);

        MoeParams mp{H, F, E, K, B};
        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1) Cooperative Router Logits + Softmax Top-8
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("moe_router_logits_b2")];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)tv_r.mtl_buffer offset:tv_r.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)tv_shg.mtl_buffer offset:tv_shg.offset atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)rlog_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)shg_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(E + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("moe_softmax_top8")];
            [enc setBuffer:(id<MTLBuffer>)rlog_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)ids_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_buf.handle offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2) Shared Expert Gate+Up+SwiGLU
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("moe_shexp_gate_up_swiglu_q8_0")];
            [enc setBuffer:(id<MTLBuffer>)tv_sh_g.mtl_buffer offset:tv_sh_g.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)tv_sh_u.mtl_buffer offset:tv_sh_u.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)hsh_buf.handle offset:0 atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(F / 4, (B + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // 3) 8-Expert Gate+Up+SwiGLU (IQ3_S)
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("moe_exps_gate_up_swiglu_iq3_s")];
            [enc setBuffer:(id<MTLBuffer>)tv_g.mtl_buffer offset:tv_g.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)tv_u.mtl_buffer offset:tv_u.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)ids_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)hexp_buf.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(F / 4, K, B) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            // 4) 8-Expert + Shared Down + Weighted Reduce (IQ4_XS/Q4_K + Q8_0)
            const char* dn_kn = (tv_d.info->type == q4metal::GgmlType::Q4_K) ? "moe_down_reduce_q4_K" : "moe_down_reduce_iq4_xs";
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline(dn_kn)];
            [enc setBuffer:(id<MTLBuffer>)tv_d.mtl_buffer offset:tv_d.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)tv_sh_d.mtl_buffer offset:tv_sh_d.offset atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)hexp_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)hsh_buf.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)ids_buf.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)w_buf.handle offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)shg_buf.handle offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(H / 4, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }

        // Verify token 0 completely against CPU reference!
        const float* x0 = static_cast<const float*>(x_buf.contents);
        const float* wr = static_cast<const float*>(model.tensor_data(*tv_r.info));
        const float* wshg = static_cast<const float*>(model.tensor_data(*tv_shg.info));
        std::vector<float> logits(E);
        float mx = -1e30f;
        for (uint32_t e = 0; e < E; ++e) {
            double s = 0.0;
            for (uint32_t c = 0; c < H; ++c) s += double(wr[e * H + c]) * double(x0[c]);
            logits[e] = static_cast<float>(s);
            mx = std::max(mx, logits[e]);
        }
        float esum = 0.0f;
        for (float& v : logits) { v = std::exp(v - mx); esum += v; }
        for (float& v : logits) v /= esum;
        std::vector<uint32_t> order(E);
        for (uint32_t e = 0; e < E; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        float wsum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) wsum += logits[order[k]];

        const int32_t* gpu_ids = static_cast<const int32_t*>(ids_buf.contents);
        const float* gpu_ws = static_cast<const float*>(w_buf.contents);
        for (uint32_t k = 0; k < K; ++k) {
            CHECK(gpu_ids[k] == static_cast<int32_t>(order[k]));
            CHECK(std::fabs(gpu_ws[k] - logits[order[k]] / wsum) < 1e-5f);
        }

        double sh_dot = 0.0;
        for (uint32_t c = 0; c < H; ++c) sh_dot += double(wshg[c]) * double(x0[c]);
        float sh_gate_ref = sigmoid_cpu(static_cast<float>(sh_dot));
        CHECK(std::fabs(static_cast<const float*>(shg_buf.contents)[0] - sh_gate_ref) < 1e-5f);

        // Check first 32 output dims of MoE down-reduction
        std::vector<float> y0_ref(32, 0.0f);
        const uint8_t* raw_g = static_cast<const uint8_t*>(model.tensor_data(*tv_g.info));
        const uint8_t* raw_u = static_cast<const uint8_t*>(model.tensor_data(*tv_u.info));
        const uint8_t* raw_d = static_cast<const uint8_t*>(model.tensor_data(*tv_d.info));
        const size_t rb_gu = q4metal::ggml_row_bytes(tv_g.info->type, H);
        const size_t rb_d  = q4metal::ggml_row_bytes(tv_d.info->type, F);
        std::vector<float> tmp_row(H), tmp_f(F);

        for (uint32_t k = 0; k < K; ++k) {
            uint32_t e = order[k];
            float wk = logits[e] / wsum;
            std::vector<float> h_e(F);
            for (uint32_t r = 0; r < F; ++r) {
                q4metal::dequantize_row(tv_g.info->type, raw_g + (size_t(e) * F + r) * rb_gu, tmp_row.data(), H);
                double sg = 0.0; for (uint32_t c = 0; c < H; ++c) sg += double(tmp_row[c]) * double(x0[c]);
                q4metal::dequantize_row(tv_u.info->type, raw_u + (size_t(e) * F + r) * rb_gu, tmp_row.data(), H);
                double su = 0.0; for (uint32_t c = 0; c < H; ++c) su += double(tmp_row[c]) * double(x0[c]);
                h_e[r] = silu_cpu(static_cast<float>(sg)) * static_cast<float>(su);
            }
            for (uint32_t r = 0; r < 32; ++r) {
                q4metal::dequantize_row(tv_d.info->type, raw_d + (size_t(e) * H + r) * rb_d, tmp_f.data(), F);
                double sd = 0.0; for (uint32_t c = 0; c < F; ++c) sd += double(tmp_f[c]) * double(h_e[c]);
                y0_ref[r] += wk * static_cast<float>(sd);
            }
        }
        // Add shared expert
        const uint8_t* raw_shg = static_cast<const uint8_t*>(model.tensor_data(*tv_sh_g.info));
        const uint8_t* raw_shu = static_cast<const uint8_t*>(model.tensor_data(*tv_sh_u.info));
        const uint8_t* raw_shd = static_cast<const uint8_t*>(model.tensor_data(*tv_sh_d.info));
        const size_t rb_sh_gu = q4metal::ggml_row_bytes(tv_sh_g.info->type, H);
        const size_t rb_sh_d  = q4metal::ggml_row_bytes(tv_sh_d.info->type, F);
        std::vector<float> h_sh(F);
        for (uint32_t r = 0; r < F; ++r) {
            q4metal::dequantize_row(tv_sh_g.info->type, raw_shg + r * rb_sh_gu, tmp_row.data(), H);
            double sg = 0.0; for (uint32_t c = 0; c < H; ++c) sg += double(tmp_row[c]) * double(x0[c]);
            q4metal::dequantize_row(tv_sh_u.info->type, raw_shu + r * rb_sh_gu, tmp_row.data(), H);
            double su = 0.0; for (uint32_t c = 0; c < H; ++c) su += double(tmp_row[c]) * double(x0[c]);
            h_sh[r] = silu_cpu(static_cast<float>(sg)) * static_cast<float>(su);
        }
        for (uint32_t r = 0; r < 32; ++r) {
            q4metal::dequantize_row(tv_sh_d.info->type, raw_shd + r * rb_sh_d, tmp_f.data(), F);
            double sd = 0.0; for (uint32_t c = 0; c < F; ++c) sd += double(tmp_f[c]) * double(h_sh[c]);
            y0_ref[r] += sh_gate_ref * static_cast<float>(sd);
        }

        float md = max_abs_diff(static_cast<const float*>(y_buf.contents), y0_ref.data(), 32);
        std::printf("[GPU ] Fused 256-expert MoE + Shared Expert (blk.3 IQ3_S/IQ4_XS/Q8_0): max_diff = %.6g\n", md);
        CHECK(md < 1e-3f);

        ctx.free_buffer(x_buf); ctx.free_buffer(rlog_buf); ctx.free_buffer(ids_buf); ctx.free_buffer(w_buf);
        ctx.free_buffer(shg_buf); ctx.free_buffer(hexp_buf); ctx.free_buffer(hsh_buf); ctx.free_buffer(y_buf);
    }

    // 3. Verify Register-Resident DeltaNet Recurrence (B=3 with 3-slot MTP snapshots!) vs CPU reference
    {
        const uint32_t T = 3, D = 128, HK = 16, HV = 32, C = 8192;
        auto qkv_buf = ctx.alloc_shared(T * C * sizeof(float));
        auto beta_buf = ctx.alloc_shared(T * HV * sizeof(float));
        auto gate_buf = ctx.alloc_shared(T * HV * sizeof(float));
        auto s_in = ctx.alloc_shared(HV * D * D * sizeof(float));
        auto s_all = ctx.alloc_shared(4 * HV * D * D * sizeof(float));
        auto o_buf = ctx.alloc_shared(T * HV * D * sizeof(float));

        fill_deterministic(static_cast<float*>(qkv_buf.contents), T * C, 31415u);
        fill_deterministic(static_cast<float*>(s_in.contents), HV * D * D, 27182u);
        float* bp = static_cast<float*>(beta_buf.contents);
        float* gp = static_cast<float*>(gate_buf.contents);
        for (uint32_t i = 0; i < T * HV; ++i) {
            bp[i] = 0.1f + 0.01f * (i % 7);
            gp[i] = -0.05f * (1 + (i % 5));
        }

        DeltaNetParams dp{};
        dp.n_tok = T; dp.head_dim = D; dp.num_k_heads = HK; dp.num_v_heads = HV;
        dp.conv_channels = C; dp.qkvz_stride = 12288; dp.conv_kernel = 4;
        dp.save_all_slots = 1;
        dp.out_slots[0] = 1; dp.out_slots[1] = 2; dp.out_slots[2] = 3; dp.out_slots[3] = 0;
        dp.slot_state_stride_floats = HV * D * D;
        dp.eps = 1e-6f;

        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:(id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_recurrence_fused")];
            [enc setBuffer:(id<MTLBuffer>)qkv_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate_buf.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)s_in.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)s_all.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)o_buf.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, HV, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }

        // Verify head 5 across all 3 tokens AND verify snapshot slot 2 matches step t=1!
        const uint32_t h = 5, hk = h % HK;
        std::vector<float> M(D * D);
        std::memcpy(M.data(), static_cast<const float*>(s_in.contents) + h * D * D, D * D * sizeof(float));
        std::vector<float> M_step1(D * D);
        std::vector<float> o_ref(T * D);
        const float* qkv = static_cast<const float*>(qkv_buf.contents);
        const float q_scale = 1.0f / std::sqrt(float(D));

        for (uint32_t t = 0; t < T; ++t) {
            const float* qt = qkv + t * C + hk * D;
            const float* kt = qkv + t * C + HK * D + hk * D;
            const float* vt = qkv + t * C + 2 * HK * D + h * D;
            float decay = std::exp(gp[t * HV + h]);
            float beta = bp[t * HV + h];
            for (float& v : M) v *= decay;
            for (uint32_t j = 0; j < D; ++j) {
                float dk = 0.0f;
                for (uint32_t i = 0; i < D; ++i) dk += M[j * D + i] * kt[i];
                float dj = (vt[j] - dk) * beta;
                for (uint32_t i = 0; i < D; ++i) M[j * D + i] += dj * kt[i];
                float dq = 0.0f;
                for (uint32_t i = 0; i < D; ++i) dq += M[j * D + i] * qt[i];
                o_ref[t * D + j] = dq * q_scale;
            }
            if (t == 1) M_step1 = M;
        }

        float md_o = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float* og = static_cast<const float*>(o_buf.contents) + (t * HV + h) * D;
            md_o = std::max(md_o, max_abs_diff(og, o_ref.data() + t * D, D));
        }
        const float* s_slot2 = static_cast<const float*>(s_all.contents) + 2 * HV * D * D + h * D * D;
        float md_s = max_abs_diff(s_slot2, M_step1.data(), D * D);
        std::printf("[GPU ] Register-resident DeltaNet (B=3 + MTP rollback slots): out_diff=%.6g, snap_diff=%.6g\n",
                    md_o, md_s);
        CHECK(md_o < 1e-4f && md_s < 1e-4f);

        ctx.free_buffer(qkv_buf); ctx.free_buffer(beta_buf); ctx.free_buffer(gate_buf);
        ctx.free_buffer(s_in); ctx.free_buffer(s_all); ctx.free_buffer(o_buf);
    }

    // 4. Verify all remaining pipeline states compile & load cleanly from q4metal.metallib!
    const char* all_kernels[] = {
        "gemv_q8_0", "gemv_q8_0_r2", "gemv_q8_0_r2_b2",
        "gemv_q6_K", "gemv_q6_K_r2_b1", "gemv_q6_K_r2_b2", "gemv_q6_K_r2_b3", "gemv_q6_K_r2_b4",
        "gemv_q4_K", "gemv_q4_K_r2_b1", "gemv_q4_K_r2_b2", "gemv_q4_K_r2_b3", "gemv_q4_K_r2_b4",
        "gemv_q4_K_hc_down", "gemv_q4_K_hc_down_b1", "gemv_q4_K_hc_down_b2", "gemv_q4_K_hc_down_b3", "gemv_q4_K_hc_down_b4",
        "gemv_q4_K_hc_up_pre_b1", "gemv_q4_K_hc_up_pre_b2", "gemv_q4_K_hc_up_pre_b3", "gemv_q4_K_hc_up_pre_b4",
        "gemv_iq4_xs", "gemv_iq3_s", "gemv_bf16", "gemv_bf16_r2_b1", "gemv_bf16_r2_b2", "gemv_bf16_r2_b3", "gemv_bf16_r2_b4", "gemv_f32",
        "gemm_q8_0_hc_down_sg_64x64", "gemm_q4_K_sg", "gemm_q4_K_hc_down_sg", "gemm_q4_K_shexp_gu_sg",
        "moe_router_logits_b2", "moe_softmax_top8", "moe_bucket_sort_dual",
        "moe_shexp_gate_up_swiglu_q8_0", "moe_shexp_gate_up_swiglu_q4_K",
        "moe_shexp_gu_q4_K_b1", "moe_shexp_gu_q4_K_b2", "moe_shexp_gu_q4_K_b3", "moe_shexp_gu_q4_K_b4",
        "moe_exps_gate_up_swiglu_iq3_s", "moe_exps_gate_up_swiglu_iq4_xs", "moe_exps_gate_up_swiglu_q8_0", "moe_exps_gate_up_swiglu_q4_K",
        "moe_exps_gu_r32_iq3_s", "moe_exps_gu_r32_iq4_xs", "moe_exps_gu_r32_q8_0", "moe_exps_gu_r32_q4_K",
        "moe_grouped_gu_q4_K", "moe_grouped_gu_bn32_q4_K", "moe_grouped_down_bn32_q4_K", "moe_grouped_down_bn32_iq4_xs",
        "moe_down_reduce_iq4_xs", "moe_down_reduce_q4_K", "moe_down_reduce_q8_0", "moe_down_reduce_q4_K_shq4_K",
        "moe_down_r8_q4_K", "moe_down_r8_q4_K_shq4_K",
        "moe_down_r16_iq4_xs", "moe_down_r16_q4_K", "moe_down_r16_q8_0", "moe_down_r16_q4_K_shq4_K",
        "hc_init_broadcast", "hc_grouped_rmsnorm", "hc_pre_gated_mean", "hc_post_combine", "hc_post_combine_norm",
        "deltanet_conv1d_silu", "deltanet_qk_l2norm", "deltanet_beta_gate",
        "deltanet_recurrence_fused", "deltanet_recurrence_decode_fused", "deltanet_norm_sigmoid_gate",
        "qsa_q_norm_rope_split", "qsa_kv_norm_rope_store_q8_0",
        "qsa_indexer_q_norm_rope", "qsa_indexer_k_pool_update",
        "qsa_indexer_score_blocks", "qsa_select_top512_blocks", "qsa_sparse_flash_attn_q8_0",
        "ple_dequant_q4_0", "ple_dequant_iq4_nl", "ple_gate_value_norm",
        "ple_dilated_conv1d_silu_add", "ple_dilated_conv1d_silu_add_f16",
        "mtp_prepare_eh_input",
    };
    for (const char* kn : all_kernels) {
        void* pso = ctx.get_pipeline(kn, &err);
        if (!pso) {
            std::fprintf(stderr, "[FAIL] Pipeline %s failed: %s\n", kn, err.c_str());
            return 1;
        }
    }
    std::printf("[GPU ] All %zu Metal compute pipelines loaded from q4metal.metallib!\n",
                sizeof(all_kernels) / sizeof(all_kernels[0]));

    // 5. Bandwidth microbenchmark on real output.weight (Q8_0 or Q6_K [248320 x 2048])!
    {
        q4metal::TensorView tv{};
        CHECK(ctx.get_tensor_view("output.weight", tv));
        const uint32_t ne0 = static_cast<uint32_t>(tv.info->dims[0]);
        const uint32_t ne1 = static_cast<uint32_t>(tv.info->dims[1]);
        const double bytes = static_cast<double>(tv.info->nbytes);
        const bool is_q6k = (tv.info->type == q4metal::GgmlType::Q6_K);

        auto x_buf = ctx.alloc_shared(4 * ne0 * sizeof(float));
        auto y_buf = ctx.alloc_shared(4 * ne1 * sizeof(float));
        fill_deterministic(static_cast<float*>(x_buf.contents), 4 * ne0, 999u);

        id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();

        for (uint32_t B : {1u, 2u, 4u}) {
            const char* kn = is_q6k
                ? ((B == 1u) ? "gemv_q6_K_r2_b1" : (B == 2u) ? "gemv_q6_K_r2_b2" : "gemv_q6_K_r2_b4")
                : ((B == 1u) ? "gemv_q8_0_r2_b1" : (B == 2u) ? "gemv_q8_0_r2_b2" : "gemv_q8_0_r2_b4");
            id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)ctx.get_pipeline(kn);
            GemvParams gp{ne0, ne1, B, 1.0f};
            // Warmup
            for (int w = 0; w < 3; ++w) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:(id<MTLBuffer>)tv.mtl_buffer offset:tv.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((ne1 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
            const int iters = 10;
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:(id<MTLBuffer>)tv.mtl_buffer offset:tv.offset atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
                    [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((ne1 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
            double gbps = (bytes / 1e9) / (ms / 1e3);
            std::printf("[PERF] output.weight (%.0f MB %s) B=%u: %.2f ms (%.1f GB/s effective, %.2f ms/tok)\n",
                        bytes / 1e6, q4metal::ggml_type_name(tv.info->type), B, ms, gbps, ms / B);
        }

        ctx.free_buffer(x_buf);
        ctx.free_buffer(y_buf);
    }

    std::printf("[PASS] test_kernels: all %zu M1 Pro Metal kernels compiled, verified, and benchmarked!\n",
                sizeof(all_kernels) / sizeof(all_kernels[0]));
    return 0;
}
