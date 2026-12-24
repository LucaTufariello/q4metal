#include "q4metal/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace q4metal {

namespace {

struct LogitCand {
    float val;
    int32_t id;
};

// Sift down min-heap of size k (smallest val at index 0; ties broken by larger id at root so smaller id wins)
inline void minheap_sift_down(LogitCand* h, int32_t k, int32_t idx) {
    while (true) {
        int32_t l = idx * 2 + 1;
        if (l >= k) break;
        int32_t r = l + 1;
        int32_t smallest = l;
        if (r < k && (h[r].val < h[l].val || (h[r].val == h[l].val && h[r].id > h[l].id))) {
            smallest = r;
        }
        if (h[smallest].val < h[idx].val || (h[smallest].val == h[idx].val && h[smallest].id > h[idx].id)) {
            std::swap(h[idx], h[smallest]);
            idx = smallest;
        } else {
            break;
        }
    }
}

inline void minheap_build(LogitCand* h, int32_t k) {
    for (int32_t i = k / 2 - 1; i >= 0; --i) {
        minheap_sift_down(h, k, i);
    }
}

inline void minheap_replace_root(LogitCand* h, int32_t k, float val, int32_t id) {
    h[0] = {val, id};
    minheap_sift_down(h, k, 0);
}

// Single-pass ARM NEON 16-wide scan extracting exact Top-K elements into out[0..k-1]
void extract_topk_neon(const float* logits, int32_t n, int32_t k, std::vector<LogitCand>& out) {
    out.resize(static_cast<size_t>(k));
    for (int32_t i = 0; i < k; ++i) {
        out[static_cast<size_t>(i)] = {logits[i], i};
    }
    LogitCand* h = out.data();
    minheap_build(h, k);
    float thresh = h[0].val;

    int32_t i = k;
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (; i + 16 <= n; i += 16) {
        float32x4_t v0 = vld1q_f32(logits + i);
        float32x4_t v1 = vld1q_f32(logits + i + 4);
        float32x4_t v2 = vld1q_f32(logits + i + 8);
        float32x4_t v3 = vld1q_f32(logits + i + 12);
        float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
        if (__builtin_expect(blk_max > thresh, 0)) {
            for (int32_t j = i; j < i + 16; ++j) {
                float v = logits[j];
                if (v > thresh) {
                    minheap_replace_root(h, k, v, j);
                    thresh = h[0].val;
                }
            }
        }
    }
#endif
    for (; i < n; ++i) {
        float v = logits[i];
        if (v > thresh) {
            minheap_replace_root(h, k, v, i);
            thresh = h[0].val;
        }
    }
}

float max_val_neon(const float* logits, int32_t n) {
    float best = logits[0];
    int32_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    if (n >= 16) {
        float32x4_t m0 = vld1q_f32(logits);
        float32x4_t m1 = vld1q_f32(logits + 4);
        float32x4_t m2 = vld1q_f32(logits + 8);
        float32x4_t m3 = vld1q_f32(logits + 12);
        i = 16;
        for (; i + 16 <= n; i += 16) {
            m0 = vmaxq_f32(m0, vld1q_f32(logits + i));
            m1 = vmaxq_f32(m1, vld1q_f32(logits + i + 4));
            m2 = vmaxq_f32(m2, vld1q_f32(logits + i + 8));
            m3 = vmaxq_f32(m3, vld1q_f32(logits + i + 12));
        }
        best = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    }
#endif
    for (; i < n; ++i) {
        if (logits[i] > best) best = logits[i];
    }
    return best;
}

}  // namespace

Sampler::Sampler(const SamplingParams& params) {
    reset(params);
}

void Sampler::reset(const SamplingParams& params) {
    params_ = params;
    rng_.seed(params.seed);
    recent_tokens_.clear();
    in_thinking_ = false;
    think_closed_ = false;
    think_tokens_ = 0;
}

bool Sampler::should_force_think_end() const {
    return params_.reasoning_budget >= 0 && in_thinking_ && !think_closed_ &&
           think_tokens_ >= params_.reasoning_budget;
}

void Sampler::accept_token(int32_t token_id) {
    if (params_.repeat_last_n > 0) {
        recent_tokens_.push_back(token_id);
        if (static_cast<int32_t>(recent_tokens_.size()) > params_.repeat_last_n) {
            recent_tokens_.erase(recent_tokens_.begin());
        }
    }
    if (token_id == params_.think_start_id) {
        in_thinking_ = true;
        think_closed_ = false;
    } else if (token_id == params_.think_end_id) {
        in_thinking_ = false;
        think_closed_ = true;
    } else if (in_thinking_) {
        ++think_tokens_;
    }
}

int32_t Sampler::argmax_neon(const float* logits, int32_t vocab_size) {
    if (vocab_size <= 0) return 0;
    float best_v = logits[0];
    int32_t best_i = 0;
    int32_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (; i + 16 <= vocab_size; i += 16) {
        float32x4_t v0 = vld1q_f32(logits + i);
        float32x4_t v1 = vld1q_f32(logits + i + 4);
        float32x4_t v2 = vld1q_f32(logits + i + 8);
        float32x4_t v3 = vld1q_f32(logits + i + 12);
        float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
        if (__builtin_expect(blk_max > best_v, 0)) {
            for (int32_t j = i; j < i + 16; ++j) {
                if (logits[j] > best_v) {
                    best_v = logits[j];
                    best_i = j;
                }
            }
        }
    }
#endif
    for (; i < vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = i;
        }
    }
    return best_i;
}

void Sampler::compute_sparse_probs(const float* logits, int32_t vocab_size, SparseProbs& out) const {
    out.clear();
    if (vocab_size <= 0) return;

    if (should_force_think_end()) {
        if (params_.think_end_id >= 0 && params_.think_end_id < vocab_size) {
            out.push_back({params_.think_end_id, 1.0f});
        }
        return;
    }

    const bool has_repeat = (params_.repeat_penalty != 1.0f && !recent_tokens_.empty());

    // Fast greedy path (NEON argmax!)
    if (params_.temperature <= 0.0f && !has_repeat) {
        out.push_back({argmax_neon(logits, vocab_size), 1.0f});
        return;
    }

    // Build candidate list without ever copying 248,320 floats when top_k is reasonable
    std::vector<LogitCand> cand;
    const int32_t k_target = (params_.top_k > 0 && params_.top_k < vocab_size) ? params_.top_k : vocab_size;

    if (!has_repeat && k_target <= 256) {
        extract_topk_neon(logits, vocab_size, k_target, cand);
    } else if (has_repeat && k_target <= 256) {
        // Extract Top-(k + recent_count) so even if every recent token gets penalized out, we still hold exact Top-K!
        int32_t k_pad = std::min<int32_t>(vocab_size, k_target + static_cast<int32_t>(recent_tokens_.size()) + 1);
        extract_topk_neon(logits, vocab_size, k_pad, cand);
        // Apply repeat penalty to any candidate appearing in recent_tokens_
        for (int32_t tid : recent_tokens_) {
            if (tid < 0 || tid >= vocab_size) continue;
            bool found = false;
            for (auto& c : cand) {
                if (c.id == tid) {
                    c.val = (c.val > 0.0f) ? (c.val / params_.repeat_penalty) : (c.val * params_.repeat_penalty);
                    found = true;
                    break;
                }
            }
            if (!found) {
                float v = logits[tid];
                v = (v > 0.0f) ? (v / params_.repeat_penalty) : (v * params_.repeat_penalty);
                cand.push_back({v, tid});
            }
        }
    } else {
        // General fallback (top_k == 0 or top_k > 256): threshold-filter around NEON max_val
        if (has_repeat) {
            std::vector<float> adj(logits, logits + vocab_size);
            for (int32_t tid : recent_tokens_) {
                if (tid >= 0 && tid < vocab_size) {
                    float& v = adj[static_cast<size_t>(tid)];
                    v = (v > 0.0f) ? (v / params_.repeat_penalty) : (v * params_.repeat_penalty);
                }
            }
            if (params_.temperature <= 0.0f) {
                out.push_back({argmax_neon(adj.data(), vocab_size), 1.0f});
                return;
            }
            float mv = max_val_neon(adj.data(), vocab_size);
            float cutoff = mv - 16.0f * params_.temperature;
            for (int32_t i = 0; i < vocab_size; ++i) {
                if (adj[static_cast<size_t>(i)] >= cutoff) cand.push_back({adj[static_cast<size_t>(i)], i});
            }
        } else {
            float mv = max_val_neon(logits, vocab_size);
            float cutoff = mv - 16.0f * params_.temperature;
            int32_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
            for (; i + 16 <= vocab_size; i += 16) {
                float32x4_t v0 = vld1q_f32(logits + i);
                float32x4_t v1 = vld1q_f32(logits + i + 4);
                float32x4_t v2 = vld1q_f32(logits + i + 8);
                float32x4_t v3 = vld1q_f32(logits + i + 12);
                float blk_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
                if (__builtin_expect(blk_max >= cutoff, 0)) {
                    for (int32_t j = i; j < i + 16; ++j) {
                        if (logits[j] >= cutoff) cand.push_back({logits[j], j});
                    }
                }
            }
#endif
            for (; i < vocab_size; ++i) {
                if (logits[i] >= cutoff) cand.push_back({logits[i], i});
            }
        }
    }

    std::sort(cand.begin(), cand.end(), [](const LogitCand& a, const LogitCand& b) {
        return (a.val != b.val) ? (a.val > b.val) : (a.id < b.id);
    });
    if (params_.temperature <= 0.0f) {
        out.push_back({cand[0].id, 1.0f});
        return;
    }
    if (static_cast<int32_t>(cand.size()) > k_target) {
        cand.resize(static_cast<size_t>(k_target));
    }

    const float inv_temp = 1.0f / params_.temperature;
    const float max_l = cand[0].val * inv_temp;
    float sum = 0.0f;
    for (auto& c : cand) {
        c.val = std::exp(c.val * inv_temp - max_l);
        sum += c.val;
    }
    const float inv_sum = 1.0f / sum;
    for (auto& c : cand) c.val *= inv_sum;

    // Min-P filter
    if (params_.min_p > 0.0f) {
        float thresh = cand[0].val * params_.min_p;
        size_t keep = 1;
        while (keep < cand.size() && cand[keep].val >= thresh) ++keep;
        cand.resize(keep);
    }

    // Top-P (nucleus) filter
    if (params_.top_p > 0.0f && params_.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < cand.size(); ++i) {
            cum += cand[i].val;
            keep = i + 1;
            if (cum >= params_.top_p) break;
        }
        cand.resize(keep);
    }

    // Renormalize into sparse out
    float final_sum = 0.0f;
    for (const auto& c : cand) final_sum += c.val;
    const float inv_final = (final_sum > 0.0f) ? (1.0f / final_sum) : 1.0f;
    out.reserve(cand.size());
    for (const auto& c : cand) {
        out.push_back({c.id, c.val * inv_final});
    }
}

void Sampler::compute_probs(const float* logits, int32_t vocab_size, std::vector<float>& probs) const {
    probs.assign(static_cast<size_t>(vocab_size), 0.0f);
    SparseProbs sp;
    compute_sparse_probs(logits, vocab_size, sp);
    for (const auto& e : sp) {
        if (e.id >= 0 && e.id < vocab_size) {
            probs[static_cast<size_t>(e.id)] = e.prob;
        }
    }
}

int32_t Sampler::sample(const float* logits, int32_t vocab_size) {
    if (should_force_think_end()) {
        accept_token(params_.think_end_id);
        return params_.think_end_id;
    }

    if (params_.temperature <= 0.0f && (params_.repeat_penalty == 1.0f || recent_tokens_.empty())) {
        int32_t best = argmax_neon(logits, vocab_size);
        accept_token(best);
        return best;
    }

    SparseProbs sp;
    compute_sparse_probs(logits, vocab_size, sp);
    if (sp.empty()) {
        accept_token(0);
        return 0;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    float cum = 0.0f;
    int32_t chosen = sp.back().id;
    for (const auto& e : sp) {
        cum += e.prob;
        if (r <= cum) {
            chosen = e.id;
            break;
        }
    }
    accept_token(chosen);
    return chosen;
}

}  // namespace q4metal
