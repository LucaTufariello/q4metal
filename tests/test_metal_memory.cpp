#include "q4metal/gguf.hpp"
#include "q4metal/kv_cache.hpp"
#include "q4metal/metal_context.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::GgufModel model;
    std::string err;
    CHECK(model.load(path, &err));
    auto cfg = model.parse_qwen4_config();

    q4metal::MetalContext ctx;
    CHECK(ctx.init(&err));
    auto info = ctx.device_info();
    std::printf("[GPU ] Device: %s (unified=%s)\n",
                info.name.c_str(), info.has_unified_memory ? "yes" : "no");
    std::printf("[GPU ] recommendedMaxWorkingSetSize = %.2f GB | maxBufferLength = %.2f GB | maxTGMem = %llu KB\n",
                info.recommended_max_working_set / 1e9,
                info.max_buffer_length / 1e9,
                (unsigned long long)(info.max_threadgroup_memory / 1024));
    CHECK(info.has_unified_memory);

    // 1. Zero-copy bind Shard 1 weights (excluding token_embd.weight!)
    CHECK(ctx.bind_model_weights(model, &err));
    std::printf("[MEM ] Bound Shard 1 zero-copy weights: %.2f GB across %zu MTLBuffers (excluded 540 MB token_embd)\n",
                ctx.bound_weight_bytes() / 1e9, ctx.bound_chunk_count());

    // token_embd.weight and per_layer_token_embd.weight must NOT be in GPU buffers
    q4metal::TensorView tv{};
    CHECK(!ctx.get_tensor_view("token_embd.weight", tv));
    CHECK(!ctx.get_tensor_view("per_layer_token_embd.weight", tv));

    // All other 910 Shard 1 tensors MUST resolve to valid zero-copy views
    int verified = 0;
    for (const auto& t : model.tensors()) {
        if (t.shard_idx != 0 || t.name == "token_embd.weight") continue;
        CHECK(ctx.get_tensor_view(t.name, tv));
        CHECK(tv.mtl_buffer != nullptr);
        CHECK(tv.info == &t);
        ++verified;
    }
    CHECK(verified == 910);

    // 2. Allocate HybridStateCache for 64K context + 4 zero-copy MTP rollback slots!
    q4metal::HybridStateCache kv;
    CHECK(kv.init(ctx, cfg, /*max_ctx=*/65536, /*num_state_slots=*/4, &err));
    auto fp = kv.footprint();
    std::printf("[MEM ] HybridStateCache (64K ctx, 4 MTP slots): %.2f MB total\n"
                "       DeltaNet states = %.2f MB | DeltaNet conv = %.2f MB | PLE conv = %.2f MB\n"
                "       QSA Q8_0 KV     = %.2f MB | QSA Indexer   = %.2f MB\n",
                fp.total_bytes() / 1e6,
                fp.deltanet_state_bytes / 1e6,
                fp.deltanet_conv_bytes / 1e6,
                fp.ple_conv_bytes / 1e6,
                fp.qsa_kv_bytes / 1e6,
                fp.qsa_indexer_bytes / 1e6);

    auto info_after = ctx.device_info();
    std::printf("[MEM ] Total GPU currentAllocatedSize = %.2f GB / %.2f GB recommendedMaxWorkingSetSize (headroom = %.2f GB)\n",
                info_after.current_allocated_bytes / 1e9,
                info_after.recommended_max_working_set / 1e9,
                (static_cast<double>(info_after.recommended_max_working_set) -
                 static_cast<double>(info_after.current_allocated_bytes)) / 1e9);

    // Must fit comfortably under macOS default wired GPU working set limit!
    CHECK(info_after.current_allocated_bytes < info_after.recommended_max_working_set);

    // 3. Test layer mapping, zero-copy speculative commit, and checkpoint save/restore
    CHECK(kv.deltanet_index(0) == 0 && kv.qsa_index(0) == -1);
    CHECK(kv.deltanet_index(3) == -1 && kv.qsa_index(3) == 0);
    CHECK(kv.deltanet_index(40) == -1 && kv.qsa_index(40) == 10);  // blk.40 MTP is QSA!

    kv.commit_speculative(2, 128);
    CHECK(kv.active_slot() == 2 && kv.seq_len() == 128);

    // Write sentinels into active slot's DeltaNet state AND blk.40 MTP tail (which lives in slot 0!)
    float* dn_ptr = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.deltanet_state_buf().contents) + kv.deltanet_state_offset(2, 0));
    dn_ptr[0] = 42.5f;
    const size_t tail_per_layer = static_cast<size_t>(cfg.indexer_key_length) * sizeof(float);
    float* bb_tail = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + (2 * 11 + 0) * tail_per_layer);
    float* mtp_tail_slot0 = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + 10 * tail_per_layer);
    float* mtp_tail_slot2 = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + (2 * 11 + 10) * tail_per_layer);
    bb_tail[0] = 7.25f;
    mtp_tail_slot0[0] = 99.5f;
    mtp_tail_slot2[0] = -1.0f;

    CHECK(kv.save_checkpoint(128));
    kv.reset();
    CHECK(kv.seq_len() == 0);
    CHECK(kv.restore_checkpoint(128));
    CHECK(kv.seq_len() == 128 && kv.active_slot() == 0);
    float* dn_restored = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.deltanet_state_buf().contents) + kv.deltanet_state_offset(0, 0));
    float* bb_restored = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents));
    float* mtp_restored = reinterpret_cast<float*>(
        static_cast<uint8_t*>(kv.qsa_idx_tail_buf().contents) + 10 * tail_per_layer);
    CHECK(dn_restored[0] == 42.5f);
    CHECK(bb_restored[0] == 7.25f);
    CHECK(mtp_restored[0] == 99.5f);

    std::printf("[PASS] test_metal_memory: 910 zero-copy GPU tensors + 64K HybridStateCache fit under M1 Pro GPU limit!\n");
    return 0;
}
