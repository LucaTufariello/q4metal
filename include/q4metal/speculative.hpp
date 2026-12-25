#pragma once

#include "q4metal/model.hpp"
#include "q4metal/sampler.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4metal {

struct GenerateConfig {
    int32_t max_tokens = 256;
    int32_t mtp_draft_max = 2;       // 0 = disable MTP, 1..3 = chained MTP draft tokens
    bool adaptive_mtp = true;        // Dynamically adjusts K based on rolling acceptance rate
    std::vector<int32_t> stop_tokens;
    SamplingParams sampling;
    const float* prev_mtp_h = nullptr;  // Optional trunk hidden state at seq_len - 1 when resuming checkpoint
};

struct GenerateStats {
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int32_t mtp_drafted = 0;
    int32_t mtp_accepted = 0;
    int32_t decode_steps = 0;

    double prefill_tok_s() const { return prefill_ms > 0.0 ? (prompt_tokens * 1000.0 / prefill_ms) : 0.0; }
    double decode_tok_s() const { return decode_ms > 0.0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
    double mtp_accept_rate() const { return mtp_drafted > 0 ? (100.0 * mtp_accepted / mtp_drafted) : 0.0; }
};

// Callback invoked for each newly committed generated token. Return false to abort early.
using TokenCallback = std::function<bool(int32_t token_id)>;
// Callback invoked right after prompt prefill completes (seq_len, h_nextn_last, prev_m2, prev_m1).
using PrefillCallback = std::function<void(int32_t seq_len, const float* h_last, int32_t prev_m2, int32_t prev_m1)>;

class SpeculativeDecoder {
public:
    explicit SpeculativeDecoder(Qwen4ExpModel& model);

    // Runs prefill + generation (with optional adaptive chained blk.40 MTP speculative decoding).
    // Returns all generated token IDs (excluding prompt) and fills stats.
    bool generate(const std::vector<int32_t>& prompt_tokens,
                  const GenerateConfig& cfg,
                  std::vector<int32_t>& generated_out,
                  GenerateStats& stats_out,
                  const TokenCallback& on_token = nullptr,
                  std::string* err_out = nullptr,
                  const PrefillCallback& on_prefill_done = nullptr);

private:
    Qwen4ExpModel& model_;
};

}  // namespace q4metal
