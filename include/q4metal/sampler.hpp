#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace q4metal {

struct SamplingParams {
    float temperature = 1.0f;          // 0.0f = greedy argmax
    int32_t top_k = 20;                // <= 0 disables
    float top_p = 0.95f;               // >= 1.0f disables
    float min_p = 0.0f;                // <= 0.0f disables
    float repeat_penalty = 1.0f;       // 1.0f disables
    int32_t repeat_last_n = 64;
    uint64_t seed = 42;

    // Qwen4 thinking/reasoning budget (matches --reasoning-budget 16384 in qwen.sh)
    int32_t reasoning_budget = -1;     // < 0 = unlimited, >= 0 = max tokens inside <think>
    int32_t think_start_id = 248068;
    int32_t think_end_id = 248069;
};

struct SparseProb {
    int32_t id = 0;
    float prob = 0.0f;
};

using SparseProbs = std::vector<SparseProb>;

inline float sparse_prob_of(const SparseProbs& sp, int32_t id) {
    for (const auto& e : sp) {
        if (e.id == id) return e.prob;
    }
    return 0.0f;
}

class Sampler {
public:
    explicit Sampler(const SamplingParams& params = {});

    void reset(const SamplingParams& params);

    // Samples a token ID from logits[vocab_size] and records it in recent history / thinking state.
    int32_t sample(const float* logits, int32_t vocab_size);

    // Fast NEON-accelerated sparse sampling distribution (only non-zero candidates, e.g. <= top_k).
    void compute_sparse_probs(const float* logits, int32_t vocab_size, SparseProbs& out) const;

    // Computes dense normalized sampling distribution p[vocab_size] (legacy wrapper over sparse).
    void compute_probs(const float* logits, int32_t vocab_size, std::vector<float>& probs) const;

    // Fast NEON argmax over logits[vocab_size].
    static int32_t argmax_neon(const float* logits, int32_t vocab_size);

    // Notifies sampler that a token was committed (updates repeat window & reasoning budget tracker).
    void accept_token(int32_t token_id);

    // True if the reasoning budget was exhausted and next token MUST be forced to </think>.
    bool should_force_think_end() const;

    int32_t think_tokens_used() const { return think_tokens_; }
    bool in_thinking() const { return in_thinking_; }
    const SamplingParams& params() const { return params_; }
    std::mt19937_64& rng() { return rng_; }

private:
    SamplingParams params_;
    std::mt19937_64 rng_;
    std::vector<int32_t> recent_tokens_;
    bool in_thinking_ = false;
    bool think_closed_ = false;
    int32_t think_tokens_ = 0;
};

}  // namespace q4metal
