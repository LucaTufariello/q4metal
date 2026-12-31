#include "q4metal/gguf.hpp"
#include "q4metal/quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::GgufModel model;
    std::string err;
    if (!model.load(path, &err)) {
        std::fprintf(stderr, "[FAIL] GgufModel::load failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("[INFO] Loaded %zu shards, %zu tensors, %zu metadata keys\n",
                model.shards().size(), model.tensors().size(), model.metadata().size());

    CHECK(model.shards().size() == 2);
    CHECK(model.tensors().size() == 912);

    // Shard 0 must be mmap'd; Shard 1 (11.52 GB PLE table) must be direct-IO with 0 bytes mapped!
    const auto& s0 = model.shards()[0];
    const auto& s1 = model.shards()[1];
    CHECK(!s0.direct_io && s0.mapped_ptr != nullptr && s0.mapped_size > 19000000000ULL);
    CHECK(s1.direct_io && s1.mapped_ptr == nullptr && s1.mapped_size == 0 && s1.fd >= 0);

    auto cfg = model.parse_qwen4_config();
    CHECK(cfg.architecture == "qwen4exp");
    CHECK(cfg.block_count == 41);
    CHECK(cfg.backbone_layers() == 40);
    CHECK(cfg.nextn_predict_layers == 1);
    CHECK(cfg.embedding_length == 2048);
    CHECK(cfg.vocab_size == 248320);
    CHECK(cfg.head_count == 16);
    CHECK(cfg.head_count_kv == 2);
    CHECK(cfg.key_length == 256);
    CHECK(cfg.rope_dim_count == 64);
    CHECK(cfg.expert_count == 256);
    CHECK(cfg.expert_used_count == 8);
    CHECK(cfg.hc_count == 4);
    CHECK(cfg.hc_low_rank == 256);
    CHECK(cfg.ple_layers.size() == 1 && cfg.ple_layers[0] == 1);
    CHECK(cfg.ple_head_offsets.size() == 16);
    CHECK(cfg.ple_head_vocab_sizes.size() == 16);
    CHECK(cfg.ple_layer_multipliers.size() == 3);
    CHECK(cfg.recurrent_layers.size() == 41);
    CHECK(cfg.compress_ratios.size() == 41);

    // Spot check key tensors in Shard 0 and Shard 1
    const auto* out_w = model.find_tensor("output.weight");
    const auto* mtp_eh = model.find_tensor("blk.40.nextn.eh_proj.weight");
    const auto* ple_w = model.find_tensor("per_layer_token_embd.weight");
    CHECK(out_w && out_w->shard_idx == 0 &&
          (out_w->type == q4metal::GgmlType::Q8_0 || out_w->type == q4metal::GgmlType::Q6_K));
    CHECK(mtp_eh && mtp_eh->shard_idx == 0 &&
          (mtp_eh->type == q4metal::GgmlType::Q8_0 || mtp_eh->type == q4metal::GgmlType::Q4_K));
    CHECK(ple_w && ple_w->shard_idx == 1 &&
          (ple_w->type == q4metal::GgmlType::Q4_0 || ple_w->type == q4metal::GgmlType::IQ4_NL));
    CHECK(ple_w->dims[0] == 128 && ple_w->dims[1] == 160003584);
    CHECK(model.tensor_data(*ple_w) == nullptr);  // Must NOT be mmap'd

    // Direct pread test of row 42 (72 bytes) from Shard 1
    const size_t row_bytes = q4metal::ggml_row_bytes(ple_w->type, ple_w->dims[0]);
    CHECK(row_bytes == 72);
    std::vector<uint8_t> raw(row_bytes);
    off_t off = static_cast<off_t>(ple_w->file_offset + 42ULL * row_bytes);
    ssize_t r = ::pread(s1.fd, raw.data(), row_bytes, off);
    CHECK(r == static_cast<ssize_t>(row_bytes));
    float dec[128]{};
    CHECK(q4metal::dequantize_row(ple_w->type, raw.data(), dec, 128));
    for (float v : dec) {
        CHECK(std::isfinite(v));
    }

    std::printf("[PASS] test_gguf: 2 shards, 912 tensors, Shard 1 F_NOCACHE direct-IO verified (0 bytes mapped).\n");
    return 0;
}
