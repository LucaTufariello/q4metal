#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4metal {

struct Qwen4ExpConfig {
    std::string architecture;
    std::string model_name;

    // Core dimensions
    int32_t block_count = 41;          // 40 backbone + 1 nextn MTP
    int32_t nextn_predict_layers = 1;  // blk.40
    int32_t backbone_layers() const { return block_count - nextn_predict_layers; }
    int32_t context_length = 1048576;
    int32_t embedding_length = 2048;
    int32_t vocab_size = 248320;
    float rms_norm_eps = 1e-6f;

    // Attention / Qwen Sparse Attention (QSA)
    int32_t head_count = 16;
    int32_t head_count_kv = 2;
    int32_t key_length = 256;
    int32_t value_length = 256;
    int32_t full_attention_interval = 4;
    int32_t rope_dim_count = 64;
    float rope_freq_base = 10000000.0f;
    int32_t rope_dim_sections[4] = {11, 11, 10, 0};

    // QSA Indexer
    int32_t indexer_head_count = 4;
    int32_t indexer_key_length = 128;
    int32_t indexer_top_k = 2048;
    std::vector<int32_t> compress_ratios;   // size = block_count (0 for DeltaNet, 4 for QSA)
    std::vector<bool> recurrent_layers;     // size = block_count (true for DeltaNet, false for QSA)

    // Gated DeltaNet SSM
    int32_t ssm_conv_kernel = 4;
    int32_t ssm_state_size = 128;
    int32_t ssm_group_count = 16;
    int32_t ssm_time_step_rank = 32;
    int32_t ssm_inner_size = 4096;

    // MoE
    int32_t expert_count = 256;
    int32_t expert_used_count = 8;
    int32_t expert_ffn_length = 512;
    int32_t shared_expert_ffn_length = 512;

    // Hyper-Connections (4-stream residual mixing)
    int32_t hc_count = 4;
    int32_t hc_low_rank = 256;

    // PLE / Engram n-gram lookup table
    std::vector<int32_t> ple_layers;             // [1]
    int32_t ple_ngram_size = 3;                  // bigrams + trigrams
    int32_t ple_heads_per_ngram = 8;             // 8 bigram + 8 trigram = 16 rows
    int32_t ple_conv_kernel = 4;
    int32_t ple_eos_token_id = 248044;
    int32_t ple_image_token_id = 248056;
    int32_t ple_embd_dim = 128;
    std::vector<int64_t> ple_layer_multipliers;  // 3 prime multipliers
    std::vector<int64_t> ple_head_offsets;       // 16 head offsets into per_layer_token_embd
    std::vector<int64_t> ple_head_vocab_sizes;   // 16 prime table sizes

    // Tokenizer / sampling metadata
    int32_t eos_token_id = 248046;
    int32_t bos_token_id = 248044;
    int32_t pad_token_id = 248044;
    int32_t default_top_k = 20;
    float default_top_p = 0.95f;
    float default_temp = 1.0f;
    std::string chat_template;

    bool is_ple_layer(int32_t layer_idx) const {
        for (int32_t l : ple_layers) {
            if (l == layer_idx) return true;
        }
        return false;
    }

    int32_t ple_total_heads() const {
        return (ple_ngram_size - 1) * ple_heads_per_ngram;
    }
};

}  // namespace q4metal
