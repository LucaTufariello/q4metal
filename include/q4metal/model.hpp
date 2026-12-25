#pragma once

#include "q4metal/config.hpp"
#include "q4metal/gguf.hpp"
#include "q4metal/kv_cache.hpp"
#include "q4metal/metal_context.hpp"
#include "q4metal/ple_streamer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4metal {

struct ForwardResult {
    const float* logits = nullptr;    // [n_logits_out, vocab_size] in unified shared memory
    const float* h_nextn = nullptr;   // [n_tok, 8192] 4-stream HC residual for MTP (valid until next forward)
    int32_t n_logits_out = 0;
    int32_t out_slots[4] = {0, 0, 0, 0};  // Ring slots written for t=0..3 when save_all_slots=true
};

struct ModelLoadOptions {
    std::string metallib_path;
    int32_t max_ctx = 65536;
    int32_t max_batch_tokens = 1024;   // Chunk size for prompt prefill (doubles MoE tile fill on >=1K prompts!)
    int32_t num_state_slots = 4;       // Zero-copy MTP rollback slots (supports K <= 3)
    size_t ple_cache_mb = 64;          // Hot-n-gram LRU cache in RAM
    int ple_io_threads = 16;           // Parallel F_NOCACHE NVMe workers (saturates M1 Pro NVMe QD)
    bool enable_mtp = true;            // When false, skips allocating 286 MB Q4_0 draft head shadow copy
    bool use_q4_draft_head = true;     // True: Q4_0 draft LM head; False: exact Q8_0 draft LM head
    int32_t grouped_gu_bn16_max_tok = 0;   // Use BN=16 grouped GU work list when n_tok <= threshold (0 = always BN=32)
};

class Qwen4ExpModel {
public:
    Qwen4ExpModel();
    ~Qwen4ExpModel();

    Qwen4ExpModel(const Qwen4ExpModel&) = delete;
    Qwen4ExpModel& operator=(const Qwen4ExpModel&) = delete;

    bool load(const std::string& first_shard_path,
              const ModelLoadOptions& opts = {},
              std::string* err_out = nullptr);

    void reset_state();

    // Prefills a prompt in chunks (updating backbone KV/DeltaNet/PLE states and
    // optionally populating blk.40 MTP QSA KV cache). Returns logits & h_nextn for the last token!
    // When resuming from a checkpoint at pos > 0, pass the saved trunk hidden state for pos - 1
    // in prev_mtp_h so blk.40's KV cache at pos - 1 is exact.
    bool prefill(const std::vector<int32_t>& tokens,
                 bool sync_mtp_kv,
                 ForwardResult& out,
                 std::string* err_out = nullptr,
                 const float* prev_mtp_h = nullptr);

    // Runs backbone forward pass for B tokens (1 <= B <= max_batch_tokens) starting at pos = kv.seq_len().
    // - If save_all_slots == true (for MTP verify, B <= 4): writes each step t's DeltaNet/PLE/indexer
    //   state to its own ring slot (returned in out.out_slots[t]) without mutating kv.seq_len() or active_slot().
    //   Caller commits via commit_speculative(accepted_slot, new_seq_len, last_m2, last_m1).
    // - If save_all_slots == false: advances active_slot and seq_len automatically!
    // - If logits_last_only == true (prefill): only computes output.weight for the final token in the batch.
    bool forward_backbone(const int32_t* tokens,
                          int32_t n_tok,
                          bool save_all_slots,
                          bool logits_last_only,
                          ForwardResult& out,
                          std::string* err_out = nullptr);

    // Runs blk.40 (NextN MTP layer) for B tokens (1 <= B <= max_batch_tokens) at MTP KV positions
    // mtp_pos0 .. mtp_pos0 + B - 1, taking candidate tokens[0..B-1] and trunk/prev-MTP hidden states
    // h_in [B, 8192].
    // If compute_logits == true, computes logits via nextn.hc_head_* + output.weight for the last token!
    // If reuse_embd_offset >= 0, reuses already-dequantized rows starting at embd_buf[reuse_embd_offset]
    // instead of re-dequantizing tokens[] on CPU (used during prefill sync).
    bool forward_mtp(const int32_t* tokens,
                     const float* h_in,
                     int32_t n_tok,
                     int32_t mtp_pos0,
                     bool compute_logits,
                     ForwardResult& out,
                     std::string* err_out = nullptr,
                     int32_t reuse_embd_offset = -1);

    // O(1) zero-copy state commit after MTP speculative verification.
    void commit_speculative(int32_t committed_slot,
                            int32_t new_seq_len,
                            int32_t prev_m2,
                            int32_t prev_m1);

    // Token history tracking for PLE bigrams/trigrams
    int32_t prev_m2() const { return prev_m2_; }
    int32_t prev_m1() const { return prev_m1_; }
    void set_ple_history(int32_t m2, int32_t m1) { prev_m2_ = m2; prev_m1_ = m1; }

    // Last consumed trunk hidden state [hc * hidden] for exact blk.40 KV continuity on checkpoint resume.
    void set_last_trunk_h(const float* h);
    const float* last_trunk_h() const { return last_trunk_h_.empty() ? nullptr : last_trunk_h_.data(); }

    const Qwen4ExpConfig& config() const { return cfg_; }
    const GgufModel& gguf() const { return gguf_; }
    MetalContext& metal() { return metal_; }
    HybridStateCache& kv_cache() { return kv_; }
    PleStreamer& ple_streamer() { return ple_; }

private:
    bool forward_backbone_impl(const int32_t* tokens,
                               int32_t n_tok,
                               bool save_all_slots,
                               int32_t logits_mode,  // 0=none, 1=last_only, 2=all
                               ForwardResult& out,
                               std::string* err_out,
                               bool ple_preloaded = false,
                               int ple_buf_idx = 0,
                               const int32_t* next_ple_tokens = nullptr,
                               int32_t next_ple_cnt = 0,
                               int32_t next_ple_m2 = -1,
                               int32_t next_ple_m1 = -1);

    struct Impl;
    std::unique_ptr<Impl> impl_;

    GgufModel gguf_;
    Qwen4ExpConfig cfg_;
    MetalContext metal_;
    HybridStateCache kv_;
    PleStreamer ple_;

    int32_t prev_m2_ = -1;
    int32_t prev_m1_ = -1;
    std::vector<float> last_trunk_h_;
};

}  // namespace q4metal
