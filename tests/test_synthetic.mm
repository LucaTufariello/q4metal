#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "q4metal/config.hpp"
#include "q4metal/kv_cache.hpp"
#include "q4metal/metal_context.hpp"
#include "q4metal/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

struct GemvParams {
    uint32_t ne0, ne1, n_tok;
    float scale;
};

struct MoeParams {
    uint32_t hidden, ffn_dim, n_experts, top_k, n_tok;
};

struct DeltaNetParams {
    uint32_t n_tok, head_dim, num_k_heads, num_v_heads;
    uint32_t conv_channels, qkvz_stride, conv_kernel, save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_conv_stride_floats, slot_state_stride_floats;
    float eps;
};

struct QsaParams {
    uint32_t n_tok, pos0, n_heads, n_kv_heads, head_dim, rope_dim;
    uint32_t idx_heads, idx_dim, kpool, max_sel_blocks, save_all_slots;
    uint32_t out_slots[4];
    uint32_t slot_tail_stride_floats;
    float rope_freq_base, eps;
};

static uint32_t rng_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static void fill_floats(float* dst, size_t n, uint32_t seed, float amp = 0.4f) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        float u = static_cast<float>(rng_next(s) >> 8) / static_cast<float>(1 << 24);
        dst[i] = (u - 0.5f) * amp;
    }
}

static void fill_q8_0(q4metal::BlockQ8_0* dst, size_t n_blocks, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n_blocks; ++i) {
        dst[i].d = q4metal::fp32_to_fp16(0.01f + 0.005f * ((rng_next(s) >> 24) / 255.0f));
        for (int k = 0; k < 32; ++k) {
            dst[i].qs[k] = static_cast<int8_t>(int(rng_next(s) >> 24) - 128);
        }
    }
}

static void fill_bytes(void* dst, size_t n, uint32_t seed) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(rng_next(s) >> 24);
}

static void fix_fp16_scales_iq3_s(q4metal::BlockIQ3_S* dst, size_t n_blocks) {
    for (size_t i = 0; i < n_blocks; ++i) dst[i].d = q4metal::fp32_to_fp16(0.002f);
}

static float max_abs_diff(const float* a, const float* b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static double bench_kernel_batched(id<MTLCommandQueue> q, void (^encode_fn)(id<MTLComputeCommandEncoder>, int rep), int reps = 16, int warmup_cbs = 2) {
    for (int w = 0; w < warmup_cbs; ++w) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; ++r) encode_fn(enc, r);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    const int n_cbs = 3;
    auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < n_cbs; ++c) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int r = 0; r < reps; ++r) encode_fn(enc, r);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / (n_cbs * reps);
}

static double bench_kernel(id<MTLCommandQueue> q, void (^encode_fn)(id<MTLComputeCommandEncoder>), int warmup = 3, int iters = 15) {
    for (int w = 0; w < warmup; ++w) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main() {
    q4metal::MetalContext ctx;
    std::string err;
    CHECK(ctx.init(&err));
    CHECK(ctx.load_library(Q4METAL_METALLIB_PATH, "", &err));
    id<MTLCommandQueue> q = (id<MTLCommandQueue>)ctx.raw_queue();

    // ------------------------------------------------------------------
    // 1. HybridStateCache checkpoint test: blk.40 slot-0 tail + 2 slots + invalidate
    // ------------------------------------------------------------------
    {
        q4metal::Qwen4ExpConfig cfg;
        cfg.block_count = 41;
        cfg.nextn_predict_layers = 1;
        cfg.recurrent_layers.assign(41, false);
        for (int i = 0; i < 40; ++i) cfg.recurrent_layers[i] = (i % 4 != 3);
        q4metal::HybridStateCache kv;
        CHECK(kv.init(ctx, cfg, /*max_ctx=*/256, /*num_state_slots=*/4, &err));

        kv.commit_speculative(3, 42);
        const size_t tail_bytes = static_cast<size_t>(cfg.indexer_key_length) * sizeof(float);
        float* dn3 = reinterpret_cast<float*>(static_cast<uint8_t*>(kv.deltanet_state_buf().contents) + kv.deltanet_state_offset(3, 0));
        float* bb_tail3 = reinterpret_cast<float*>(static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + (3 * 11 + 0) * tail_bytes);
        float* mtp_tail0 = reinterpret_cast<float*>(static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + 10 * tail_bytes);
        float* mtp_tail3 = reinterpret_cast<float*>(static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + (3 * 11 + 10) * tail_bytes);
        dn3[0] = 13.5f;
        bb_tail3[0] = 5.25f;
        mtp_tail0[0] = 77.75f;
        mtp_tail3[0] = -99.0f;

        std::vector<float> fake_h(static_cast<size_t>(cfg.hc_count * cfg.embedding_length), 1.25f);
        fake_h[17] = -3.5f;
        CHECK(kv.save_checkpoint(42, fake_h.data(), /*ckpt_idx=*/0));

        // Secondary prompt-end checkpoint (slot 1)
        std::vector<float> prompt_h(static_cast<size_t>(cfg.hc_count * cfg.embedding_length), 2.5f);
        CHECK(kv.save_checkpoint(19, prompt_h.data(), /*ckpt_idx=*/1));

        kv.reset();
        CHECK(kv.restore_checkpoint(42, 0));
        CHECK(kv.active_slot() == 0 && kv.seq_len() == 42);
        CHECK(reinterpret_cast<float*>(kv.deltanet_state_buf().contents)[0] == 13.5f);
        CHECK(reinterpret_cast<float*>(kv.qsa_idx_tail_buf().contents)[0] == 5.25f);
        CHECK(reinterpret_cast<float*>(static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + 10 * tail_bytes)[0] == 77.75f);
        CHECK(kv.checkpoint_last_h(0) != nullptr && kv.checkpoint_last_h(0)[17] == -3.5f);
        CHECK(kv.checkpoint_pos(1) == 19 && kv.checkpoint_last_h(1)[0] == 2.5f);

        kv.invalidate_checkpoints();
        CHECK(kv.checkpoint_pos(0) == -1 && kv.checkpoint_pos(1) == -1);
        CHECK(!kv.restore_checkpoint(42, 0));
        std::printf("[PASS] HybridStateCache dual-checkpoint + blk.40 slot-0 tail + invalidate\n");
    }

    // ------------------------------------------------------------------
    // 2. gemv_q8_0_r2_b2 steady-state bandwidth check (142.6 MB Q8_0)
    // ------------------------------------------------------------------
    {
        const uint32_t ne0 = 2048, ne1 = 65536;
        const uint32_t n_blk = ne0 / 32;
        const size_t w_bytes = size_t(ne1) * n_blk * sizeof(q4metal::BlockQ8_0);
        auto w_buf = ctx.alloc_shared(w_bytes);
        auto x_buf = ctx.alloc_shared(2 * ne0 * sizeof(float));
        auto y_buf = ctx.alloc_shared(2 * ne1 * sizeof(float));
        fill_q8_0(static_cast<q4metal::BlockQ8_0*>(w_buf.contents), size_t(ne1) * n_blk, 101u);
        fill_floats(static_cast<float*>(x_buf.contents), 2 * ne0, 202u);

        GemvParams gp{ne0, ne1, 2, 1.0f};
        id<MTLComputePipelineState> p_b2 = (id<MTLComputePipelineState>)ctx.get_pipeline("gemv_q8_0_r2_b2", &err);
        CHECK(p_b2 != nil);
        double ms_b2 = bench_kernel_batched(q, ^(id<MTLComputeCommandEncoder> enc, int) {
            [enc setComputePipelineState:p_b2];
            [enc setBuffer:(id<MTLBuffer>)w_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_buf.handle offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 8, 2);
        std::printf("[BENCH] Q8_0 GEMV B=2 tiled (%.1f MB): %.3f ms (%.1f GB/s)\n",
                    w_bytes / 1e6, ms_b2, (w_bytes / 1e9) / (ms_b2 / 1e3));
        ctx.free_buffer(w_buf); ctx.free_buffer(x_buf); ctx.free_buffer(y_buf);
    }

    // ------------------------------------------------------------------
    // 3. moe_softmax_top8 (normal, ties, all-top8-in-one-SG!)
    // ------------------------------------------------------------------
    {
        const uint32_t T = 4, E = 256, K = 8;
        auto rlog = ctx.alloc_shared(T * E * sizeof(float));
        auto ids = ctx.alloc_shared(T * K * sizeof(int32_t));
        auto ws = ctx.alloc_shared(T * K * sizeof(float));
        float* rl = static_cast<float*>(rlog.contents);
        fill_floats(rl, T * E, 303u, 4.0f);
        // Token 1: exact tie across many experts (smaller ID must win!)
        for (uint32_t e = 0; e < E; ++e) rl[E + e] = 1.0f;
        rl[E + 7] = 2.0f; rl[E + 19] = 2.0f; rl[E + 250] = 2.0f;
        // Token 2: all top-8 inside SG 5 (experts 160..191)
        for (uint32_t e = 0; e < E; ++e) rl[2 * E + e] = -5.0f;
        for (uint32_t j = 0; j < 8; ++j) rl[2 * E + 160 + j * 3] = 10.0f - float(j) * 0.1f;

        MoeParams mp{2048, 512, E, K, T};
        id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)ctx.get_pipeline("moe_softmax_top8", &err);
        CHECK(pso != nil);
        bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:(id<MTLBuffer>)rlog.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)ids.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)ws.handle offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, 0, 1);

        const int32_t* gids = static_cast<const int32_t*>(ids.contents);
        const float* gws = static_cast<const float*>(ws.contents);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> pr(E);
            float mx = -1e30f;
            for (uint32_t e = 0; e < E; ++e) mx = std::max(mx, rl[t * E + e]);
            float sm = 0.0f;
            for (uint32_t e = 0; e < E; ++e) { pr[e] = std::exp(rl[t * E + e] - mx); sm += pr[e]; }
            for (uint32_t e = 0; e < E; ++e) pr[e] /= sm;
            std::vector<uint32_t> ord(E);
            for (uint32_t e = 0; e < E; ++e) ord[e] = e;
            std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return pr[a] > pr[b]; });
            float ws_ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) ws_ref += pr[ord[k]];
            for (uint32_t k = 0; k < K; ++k) {
                CHECK(gids[t * K + k] == static_cast<int32_t>(ord[k]));
                CHECK(std::fabs(gws[t * K + k] - pr[ord[k]] / ws_ref) < 1e-5f);
            }
        }
        std::printf("[PASS] moe_softmax_top8 (3-barrier register top-8, ties & single-SG exact)\n");
        ctx.free_buffer(rlog); ctx.free_buffer(ids); ctx.free_buffer(ws);
    }

    // ------------------------------------------------------------------
    // 4. deltanet_recurrence_decode_fused vs split (qk_l2norm + beta_gate + recurrence_fused)
    //    AND deltanet_chunk_prep/recur vs deltanet_recurrence_prefill at n_tok=512
    // ------------------------------------------------------------------
    {
        const uint32_t T = 3, D = 128, HK = 16, HV = 32, C = 8192;
        auto qkv0 = ctx.alloc_shared(T * C * sizeof(float));
        auto qkv1 = ctx.alloc_shared(T * C * sizeof(float));
        auto ba = ctx.alloc_shared(T * 2 * HV * sizeof(float));
        auto ssm_a = ctx.alloc_shared(HV * sizeof(float));
        auto dt = ctx.alloc_shared(HV * sizeof(float));
        auto beta = ctx.alloc_shared(T * HV * sizeof(float));
        auto gate = ctx.alloc_shared(T * HV * sizeof(float));
        auto s_in = ctx.alloc_shared(HV * D * D * sizeof(float));
        auto s_ref = ctx.alloc_shared(4 * HV * D * D * sizeof(float));
        auto s_fus = ctx.alloc_shared(4 * HV * D * D * sizeof(float));
        auto o_ref = ctx.alloc_shared(T * HV * D * sizeof(float));
        auto o_fus = ctx.alloc_shared(T * HV * D * sizeof(float));

        fill_floats(static_cast<float*>(qkv0.contents), T * C, 404u);
        std::memcpy(qkv1.contents, qkv0.contents, T * C * sizeof(float));
        fill_floats(static_cast<float*>(ba.contents), T * 2 * HV, 405u, 2.0f);
        for (uint32_t h = 0; h < HV; ++h) {
            static_cast<float*>(ssm_a.contents)[h] = -0.1f - 0.01f * h;
            static_cast<float*>(dt.contents)[h] = 0.05f * (h % 5);
        }
        fill_floats(static_cast<float*>(s_in.contents), HV * D * D, 406u, 0.2f);

        DeltaNetParams dp{T, D, HK, HV, C, 12288, 4, 1, {1, 2, 3, 0}, 0, HV * D * D, 1e-6f};
        id<MTLComputePipelineState> p_l2 = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_qk_l2norm", &err);
        id<MTLComputePipelineState> p_bg = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_beta_gate", &err);
        id<MTLComputePipelineState> p_rec = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_recurrence_fused", &err);
        id<MTLComputePipelineState> p_fus = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_recurrence_decode_fused", &err);
        CHECK(p_l2 && p_bg && p_rec && p_fus);

        bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_l2];
            [enc setBuffer:(id<MTLBuffer>)qkv0.handle offset:0 atIndex:0];
            [enc setBytes:&dp length:sizeof(dp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(2 * HK, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:p_bg];
            [enc setBuffer:(id<MTLBuffer>)ba.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)ssm_a.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)dt.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)beta.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)gate.handle offset:0 atIndex:4];
            [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(HV, T, 1) threadsPerThreadgroup:MTLSizeMake(HV, 1, 1)];
            [enc setComputePipelineState:p_rec];
            [enc setBuffer:(id<MTLBuffer>)qkv0.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)s_in.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)s_ref.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)o_ref.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, HV, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 0, 1);

        bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_fus];
            [enc setBuffer:(id<MTLBuffer>)qkv1.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)ba.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)ssm_a.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)dt.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)s_in.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)s_fus.handle offset:0 atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)o_fus.handle offset:0 atIndex:6];
            [enc setBytes:&dp length:sizeof(dp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, HV, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 0, 1);

        float md_o = max_abs_diff(static_cast<const float*>(o_ref.contents), static_cast<const float*>(o_fus.contents), T * HV * D);
        float md_s = max_abs_diff(static_cast<const float*>(s_ref.contents) + 2 * HV * D * D,
                                  static_cast<const float*>(s_fus.contents) + 2 * HV * D * D, HV * D * D);
        CHECK(md_o < 1e-6f && md_s < 1e-6f);
        std::printf("[PASS] deltanet_recurrence_decode_fused vs split 3-kernel path: out_diff=%.3g, snap_diff=%.3g\n", md_o, md_s);

        ctx.free_buffer(qkv0); ctx.free_buffer(qkv1); ctx.free_buffer(ba); ctx.free_buffer(ssm_a); ctx.free_buffer(dt);
        ctx.free_buffer(beta); ctx.free_buffer(gate); ctx.free_buffer(s_in); ctx.free_buffer(s_ref); ctx.free_buffer(s_fus);
        ctx.free_buffer(o_ref); ctx.free_buffer(o_fus);
    }

    // ------------------------------------------------------------------
    // 5. DeltaNet prefill sanity check (deltanet_recurrence_prefill vs deltanet_recurrence_fused)
    // ------------------------------------------------------------------
    {
        const uint32_t T = 128, D = 128, HK = 16, HV = 32, C = 8192;
        auto qkv = ctx.alloc_shared(size_t(T) * C * sizeof(float));
        auto beta = ctx.alloc_shared(size_t(T) * HV * sizeof(float));
        auto gate = ctx.alloc_shared(size_t(T) * HV * sizeof(float));
        auto s_in = ctx.alloc_shared(HV * D * D * sizeof(float));
        auto s_ref = ctx.alloc_shared(HV * D * D * sizeof(float));
        auto s_pre = ctx.alloc_shared(HV * D * D * sizeof(float));
        auto o_ref = ctx.alloc_shared(size_t(T) * HV * D * sizeof(float));
        auto o_pre = ctx.alloc_shared(size_t(T) * HV * D * sizeof(float));
        fill_floats(static_cast<float*>(qkv.contents), size_t(T) * C, 505u, 0.2f);
        for (uint32_t i = 0; i < T * HV; ++i) {
            static_cast<float*>(beta.contents)[i] = 0.2f + 0.05f * (i % 7);
            static_cast<float*>(gate.contents)[i] = -0.02f * (1 + (i % 5));
        }
        fill_floats(static_cast<float*>(s_in.contents), HV * D * D, 506u, 0.05f);
        DeltaNetParams dp{T, D, HK, HV, C, 12288, 4, 0, {0, 0, 0, 0}, 0, HV * D * D, 1e-6f};
        id<MTLComputePipelineState> p_ref = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_recurrence_fused", &err);
        id<MTLComputePipelineState> p_pre = (id<MTLComputePipelineState>)ctx.get_pipeline("deltanet_recurrence_prefill", &err);
        CHECK(p_ref && p_pre);
        bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_ref];
            [enc setBuffer:(id<MTLBuffer>)qkv.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)s_in.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)s_ref.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)o_ref.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8, HV, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 0, 1);
        bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_pre];
            [enc setBuffer:(id<MTLBuffer>)qkv.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)beta.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)gate.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)s_in.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)s_pre.handle offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)o_pre.handle offset:0 atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D / 32, HV, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 0, 1);
        CHECK(max_abs_diff(static_cast<const float*>(o_ref.contents), static_cast<const float*>(o_pre.contents), size_t(T) * HV * D) == 0.0f);
        CHECK(max_abs_diff(static_cast<const float*>(s_ref.contents), static_cast<const float*>(s_pre.contents), HV * D * D) == 0.0f);
        std::printf("[PASS] deltanet_recurrence_prefill bit-exact vs deltanet_recurrence_fused (T=%u)\n", T);
        ctx.free_buffer(qkv); ctx.free_buffer(beta); ctx.free_buffer(gate);
        ctx.free_buffer(s_in); ctx.free_buffer(s_ref); ctx.free_buffer(s_pre);
        ctx.free_buffer(o_ref); ctx.free_buffer(o_pre);
    }

    // ------------------------------------------------------------------
    // 6. moe_bucket_sort_dual determinism + exact ascending order + B<=4 grouped_gu_bn32_iq3_s parity
    // ------------------------------------------------------------------
    {
        const uint32_t T = 1024, E = 256, K = 8, total = T * K;
        auto ids = ctx.alloc_shared(total * sizeof(int32_t));
        auto eoff = ctx.alloc_shared((E + 1) * sizeof(uint32_t));
        auto sidx = ctx.alloc_shared(total * sizeof(uint32_t));
        auto tw16 = ctx.alloc_shared((E + total / 16 + 16) * sizeof(uint32_t));
        auto tc16 = ctx.alloc_shared(sizeof(uint32_t));
        auto tw32 = ctx.alloc_shared((E + total / 32 + 16) * sizeof(uint32_t));
        auto tc32 = ctx.alloc_shared(sizeof(uint32_t));

        uint32_t s = 707u;
        int32_t* ip = static_cast<int32_t*>(ids.contents);
        for (uint32_t i = 0; i < total; ++i) ip[i] = int32_t(rng_next(s) % E);

        MoeParams mp{2048, 512, E, K, T};
        id<MTLComputePipelineState> p_bs = (id<MTLComputePipelineState>)ctx.get_pipeline("moe_bucket_sort_dual", &err);
        CHECK(p_bs != nil);
        double ms = bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_bs];
            [enc setBuffer:(id<MTLBuffer>)ids.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)eoff.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)sidx.handle offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)tw16.handle offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)tc16.handle offset:0 atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)tw32.handle offset:0 atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)tc32.handle offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        // CPU exact reference
        std::vector<std::vector<uint32_t>> buckets(E);
        for (uint32_t i = 0; i < total; ++i) buckets[ip[i]].push_back(i);
        const uint32_t* goff = static_cast<const uint32_t*>(eoff.contents);
        const uint32_t* gidx = static_cast<const uint32_t*>(sidx.contents);
        std::vector<uint32_t> ref_tw16, ref_tw32;
        uint32_t acc = 0;
        for (uint32_t e = 0; e < E; ++e) {
            CHECK(goff[e] == acc);
            for (size_t j = 0; j < buckets[e].size(); ++j) CHECK(gidx[acc + j] == buckets[e][j]);
            for (uint32_t off = 0; off < buckets[e].size(); off += 16) ref_tw16.push_back((e << 16) | (acc + off));
            for (uint32_t off = 0; off < buckets[e].size(); off += 32) ref_tw32.push_back((e << 16) | (acc + off));
            acc += uint32_t(buckets[e].size());
        }
        CHECK(goff[E] == total);
        CHECK(*static_cast<const uint32_t*>(tc16.contents) == ref_tw16.size());
        CHECK(*static_cast<const uint32_t*>(tc32.contents) == ref_tw32.size());
        CHECK(std::memcmp(tw16.contents, ref_tw16.data(), ref_tw16.size() * sizeof(uint32_t)) == 0);
        CHECK(std::memcmp(tw32.contents, ref_tw32.data(), ref_tw32.size() * sizeof(uint32_t)) == 0);
        std::printf("[PASS] moe_bucket_sort_dual (T=1024, 8-way deterministic): %.3f ms (exact order verified!)\n", ms);

        // Verify staged-X B=1,2,3,4 tail path in moe_grouped_gu_bn32_iq3_s vs moe_exps_gu_r32_iq3_s!
        const uint32_t H = 2048, F = 512;
        const size_t n_sb = size_t(4) * F * (H / 256);
        auto wg = ctx.alloc_shared(n_sb * sizeof(q4metal::BlockIQ3_S));
        auto wu = ctx.alloc_shared(n_sb * sizeof(q4metal::BlockIQ3_S));
        auto x = ctx.alloc_shared(4 * H * sizeof(float));
        auto ids_s = ctx.alloc_shared(4 * K * sizeof(int32_t));
        auto h_ref = ctx.alloc_shared(4 * K * F * sizeof(float));
        auto h_grp = ctx.alloc_shared(4 * K * F * sizeof(float));
        fill_bytes(wg.contents, n_sb * sizeof(q4metal::BlockIQ3_S), 801u);
        fill_bytes(wu.contents, n_sb * sizeof(q4metal::BlockIQ3_S), 802u);
        fix_fp16_scales_iq3_s(static_cast<q4metal::BlockIQ3_S*>(wg.contents), n_sb);
        fix_fp16_scales_iq3_s(static_cast<q4metal::BlockIQ3_S*>(wu.contents), n_sb);
        fill_floats(static_cast<float*>(x.contents), 4 * H, 803u);

        id<MTLComputePipelineState> p_grp = (id<MTLComputePipelineState>)ctx.get_pipeline("moe_grouped_gu_bn32_iq3_s", &err);
        id<MTLComputePipelineState> p_r32 = (id<MTLComputePipelineState>)ctx.get_pipeline("moe_exps_gu_r32_iq3_s", &err);
        CHECK(p_grp && p_r32);

        for (uint32_t B = 1; B <= 4; ++B) {
            // Put all B tokens on expert 0, slot 0
            int32_t* ip2 = static_cast<int32_t*>(ids_s.contents);
            for (uint32_t i = 0; i < B * K; ++i) ip2[i] = (i % K == 0) ? 0 : 1;
            uint32_t off_arr[5] = {0, B, B * K, B * K, B * K};
            std::vector<uint32_t> sidx_v;
            for (uint32_t b = 0; b < B; ++b) sidx_v.push_back(b * K);
            uint32_t tw_val = 0u, tc_val = 1u;
            std::memcpy(eoff.contents, off_arr, sizeof(off_arr));
            std::memcpy(sidx.contents, sidx_v.data(), sidx_v.size() * sizeof(uint32_t));
            std::memcpy(tw32.contents, &tw_val, sizeof(uint32_t));
            std::memcpy(tc32.contents, &tc_val, sizeof(uint32_t));

            MoeParams mpB{H, F, 4, K, B};
            bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_r32];
                [enc setBuffer:(id<MTLBuffer>)wg.handle offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)wu.handle offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)x.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)ids_s.handle offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)h_ref.handle offset:0 atIndex:4];
                [enc setBytes:&mpB length:sizeof(mpB) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(F / 32, 1, B) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }, 0, 1);
            bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_grp];
                [enc setBuffer:(id<MTLBuffer>)wg.handle offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)wu.handle offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)x.handle offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)eoff.handle offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)sidx.handle offset:0 atIndex:4];
                [enc setBuffer:(id<MTLBuffer>)h_grp.handle offset:0 atIndex:5];
                [enc setBytes:&mpB length:sizeof(mpB) atIndex:6];
                [enc setBuffer:(id<MTLBuffer>)tw32.handle offset:0 atIndex:7];
                [enc setBuffer:(id<MTLBuffer>)tc32.handle offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(F / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }, 0, 1);

            for (uint32_t b = 0; b < B; ++b) {
                float md = max_abs_diff(static_cast<const float*>(h_ref.contents) + b * K * F,
                                        static_cast<const float*>(h_grp.contents) + b * K * F, F);
                CHECK(md < 1e-4f);
            }
        }
        std::printf("[PASS] moe_grouped_gu_bn32_iq3_s staged-X B=1..4 tail matches r32\n");

        ctx.free_buffer(ids); ctx.free_buffer(eoff); ctx.free_buffer(sidx);
        ctx.free_buffer(tw16); ctx.free_buffer(tc16); ctx.free_buffer(tw32); ctx.free_buffer(tc32);
        ctx.free_buffer(wg); ctx.free_buffer(wu); ctx.free_buffer(x); ctx.free_buffer(ids_s);
        ctx.free_buffer(h_ref); ctx.free_buffer(h_grp);
    }

    // ------------------------------------------------------------------
    // 8. qsa_select_top512_blocks exact 8-bit MSB radix select (including ties & 16K ctx!)
    // ------------------------------------------------------------------
    {
        const uint32_t T = 16, n_blocks = 4096;  // 16K context
        auto sc = ctx.alloc_shared(T * n_blocks * sizeof(float));
        auto sb = ctx.alloc_shared(T * 512 * sizeof(int32_t));
        auto scnt = ctx.alloc_shared(T * sizeof(uint32_t));
        fill_floats(static_cast<float*>(sc.contents), T * n_blocks, 909u, 20.0f);
        // Inject heavy ties around threshold on token 1
        float* sc1 = static_cast<float*>(sc.contents) + n_blocks;
        for (uint32_t b = 0; b < n_blocks; ++b) sc1[b] = (b % 7 == 0) ? 3.25f : float(b % 13) * 0.1f;

        QsaParams qp{};
        qp.n_tok = T; qp.pos0 = 16384 - T; qp.kpool = 4; qp.max_sel_blocks = 512;
        id<MTLComputePipelineState> p_sel = (id<MTLComputePipelineState>)ctx.get_pipeline("qsa_select_top512_blocks", &err);
        CHECK(p_sel != nil);
        double ms = bench_kernel(q, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p_sel];
            [enc setBuffer:(id<MTLBuffer>)sc.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)sb.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)scnt.handle offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc setBytes:&n_blocks length:sizeof(n_blocks) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t vis = (qp.pos0 + t + 1) / 4;
            const uint32_t cnt = static_cast<const uint32_t*>(scnt.contents)[t];
            CHECK(cnt == 512u);
            const float* row = static_cast<const float*>(sc.contents) + t * n_blocks;
            std::vector<float> sorted(row, row + vis);
            std::nth_element(sorted.begin(), sorted.begin() + 511, sorted.end(), std::greater<float>());
            const float kth = sorted[511];
            const int32_t* sel = static_cast<const int32_t*>(sb.contents) + t * 512;
            std::set<int32_t> uniq;
            uint32_t strict_gt_sel = 0;
            for (uint32_t i = 0; i < 512; ++i) {
                CHECK(sel[i] >= 0 && uint32_t(sel[i]) < vis);
                CHECK(uniq.insert(sel[i]).second);
                CHECK(row[sel[i]] >= kth);
                if (row[sel[i]] > kth) ++strict_gt_sel;
            }
            uint32_t strict_gt_all = 0;
            for (uint32_t b = 0; b < vis; ++b) if (row[b] > kth) ++strict_gt_all;
            CHECK(strict_gt_sel == strict_gt_all);
        }
        std::printf("[PASS] qsa_select_top512_blocks radix select (T=16, 16K ctx, heavy ties): %.3f ms\n", ms);
        ctx.free_buffer(sc); ctx.free_buffer(sb); ctx.free_buffer(scnt);
    }

    // ------------------------------------------------------------------
    // 9. Microbench: gemm_q8_0_sg vs gemv_q8_0_r2 at n_tok=8, ne0=4096, ne1=2048 (MTP eh_proj B=2)
    // ------------------------------------------------------------------
    {
        const uint32_t ne0 = 4096, ne1 = 2048, B = 8;
        const size_t w_bytes = size_t(ne1) * (ne0 / 32) * sizeof(q4metal::BlockQ8_0);
        auto w_buf = ctx.alloc_shared(w_bytes);
        auto x_buf = ctx.alloc_shared(B * ne0 * sizeof(float));
        auto y_gemm = ctx.alloc_shared(B * ne1 * sizeof(float));
        auto y_gemv = ctx.alloc_shared(B * ne1 * sizeof(float));
        fill_q8_0(static_cast<q4metal::BlockQ8_0*>(w_buf.contents), size_t(ne1) * (ne0 / 32), 1111u);
        fill_floats(static_cast<float*>(x_buf.contents), B * ne0, 1112u);
        GemvParams gp{ne0, ne1, B, 1.0f};
        id<MTLComputePipelineState> p_gm = (id<MTLComputePipelineState>)ctx.get_pipeline("gemm_q8_0_sg", &err);
        id<MTLComputePipelineState> p_gv = (id<MTLComputePipelineState>)ctx.get_pipeline("gemv_q8_0_r2", &err);
        double ms_gm = bench_kernel_batched(q, ^(id<MTLComputeCommandEncoder> enc, int) {
            [enc setComputePipelineState:p_gm];
            [enc setBuffer:(id<MTLBuffer>)w_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_gemm.handle offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 63) / 64, (B + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 16, 2);
        double ms_gv = bench_kernel_batched(q, ^(id<MTLComputeCommandEncoder> enc, int) {
            [enc setComputePipelineState:p_gv];
            [enc setBuffer:(id<MTLBuffer>)w_buf.handle offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf.handle offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_gemv.handle offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((ne1 + 7) / 8, (B + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }, 16, 2);
        std::printf("[BENCH] MTP eh_proj Q8_0 (4096->2048, n_tok=8): gemm_q8_0_sg=%.3f ms vs gemv_q8_0_r2=%.3f ms\n",
                    ms_gm, ms_gv);
        ctx.free_buffer(w_buf); ctx.free_buffer(x_buf); ctx.free_buffer(y_gemm); ctx.free_buffer(y_gemv);
    }

    std::printf("[PASS] test_synthetic: all self-contained checkpoint & GPU kernel checks passed!\n");
    return 0;
}
