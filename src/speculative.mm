#include "q4metal/speculative.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <random>

namespace q4metal {

namespace {

bool is_stop_token(int32_t tok, const std::vector<int32_t>& stops) {
    for (int32_t s : stops) {
        if (tok == s) return true;
    }
    return false;
}

int32_t argmax_f32(const float* logits, int32_t n) {
    return Sampler::argmax_neon(logits, n);
}

int32_t sample_from_sparse(const SparseProbs& sp, std::mt19937_64& rng) {
    if (sp.empty()) return 0;
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), c = 0.0f;
    for (const auto& e : sp) {
        c += e.prob;
        if (r <= c) return e.id;
    }
    return sp.back().id;
}

}  // namespace

SpeculativeDecoder::SpeculativeDecoder(Qwen4ExpModel& model) : model_(model) {}

bool SpeculativeDecoder::generate(const std::vector<int32_t>& prompt_tokens,
                                  const GenerateConfig& cfg,
                                  std::vector<int32_t>& generated_out,
                                  GenerateStats& stats_out,
                                  const TokenCallback& on_token,
                                  std::string* err_out,
                                  const PrefillCallback& on_prefill_done) {
    generated_out.clear();
    stats_out = GenerateStats{};
    if (prompt_tokens.empty()) {
        if (err_out) *err_out = "Empty prompt";
        return false;
    }
    if (cfg.max_tokens <= 0) return true;

    const int32_t vocab_size = model_.config().vocab_size;
    const size_t HCD = static_cast<size_t>(model_.config().hc_count * model_.config().embedding_length);
    const int32_t mtp_cap = std::clamp(cfg.mtp_draft_max, 0,
                                       std::min<int32_t>(3, model_.kv_cache().num_state_slots() - 1));
    const bool use_mtp = (mtp_cap > 0) && (model_.config().nextn_predict_layers >= 1);

    Sampler sampler(cfg.sampling);

    // 1. Prefill prompt
    auto t_pf0 = std::chrono::steady_clock::now();
    ForwardResult pf_out{};
    if (!model_.prefill(prompt_tokens, /*sync_mtp_kv=*/use_mtp, pf_out, err_out, cfg.prev_mtp_h)) {
        return false;
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    stats_out.prompt_tokens = static_cast<int32_t>(prompt_tokens.size());
    stats_out.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
    model_.set_last_trunk_h(pf_out.h_nextn);
    if (on_prefill_done) {
        on_prefill_done(model_.kv_cache().seq_len(), pf_out.h_nextn, model_.prev_m2(), model_.prev_m1());
    }

    // Save trunk hidden state of the final prompt token (for MTP)
    std::vector<float> pending_mtp_h;
    std::vector<int32_t> pending_mtp_toks;
    if (use_mtp) {
        pending_mtp_h.assign(pf_out.h_nextn, pf_out.h_nextn + HCD);
    }

    // Sample first generated token from prefill logits
    int32_t cur_tok = sampler.sample(pf_out.logits, vocab_size);
    generated_out.push_back(cur_tok);
    stats_out.generated_tokens = 1;
    if (on_token && !on_token(cur_tok)) return true;
    if (is_stop_token(cur_tok, cfg.stop_tokens) || stats_out.generated_tokens >= cfg.max_tokens) {
        return true;
    }

    // 2. Decode loop
    auto t_dec0 = std::chrono::steady_clock::now();

    if (!use_mtp) {
        // Pure 1-token backbone decode
        while (stats_out.generated_tokens < cfg.max_tokens) {
            ForwardResult dec_out{};
            if (!model_.forward_backbone(&cur_tok, 1, false, /*logits_last_only=*/true, dec_out, err_out)) {
                return false;
            }
            model_.set_last_trunk_h(dec_out.h_nextn);
            ++stats_out.decode_steps;
            cur_tok = sampler.sample(dec_out.logits, vocab_size);
            generated_out.push_back(cur_tok);
            ++stats_out.generated_tokens;
            if (on_token && !on_token(cur_tok)) break;
            if (is_stop_token(cur_tok, cfg.stop_tokens)) break;
        }
    } else {
        // Native Chained MTP Speculative Decoding (blk.40) with fused KV sync + draft!
        // mtp_pos tracks the next KV position to write in blk.40.
        // After prefilling L tokens, blk.40 wrote positions 0 .. L-2, so mtp_pos = L - 1.
        int32_t mtp_pos = model_.kv_cache().seq_len() - 1;
        pending_mtp_toks.push_back(cur_tok);

        const bool greedy = (cfg.sampling.temperature <= 0.0f);
        int32_t cur_k = std::min(mtp_cap, 2);  // Start at K=2 (or 1 if mtp_cap==1)
        int32_t streak_full_accept = 0;
        int32_t streak_reject = 0;

        SparseProbs draft_probs[3];
        SparseProbs target_probs;
        SparseProbs residual_probs;
        std::vector<float> draft_h(HCD);

        while (stats_out.generated_tokens < cfg.max_tokens) {
            const int32_t remaining = cfg.max_tokens - stats_out.generated_tokens;
            const int32_t K = std::min<int32_t>(cur_k, std::max<int32_t>(1, remaining - 1));
            if (remaining <= 1 || model_.kv_cache().seq_len() + K + 1 > model_.kv_cache().max_ctx()) {
                // Final single token (or context boundary): plain backbone step
                ForwardResult dec_out{};
                if (!model_.forward_backbone(&cur_tok, 1, false, true, dec_out, err_out)) return false;
                model_.set_last_trunk_h(dec_out.h_nextn);
                ++stats_out.decode_steps;
                cur_tok = sampler.sample(dec_out.logits, vocab_size);
                generated_out.push_back(cur_tok);
                ++stats_out.generated_tokens;
                if (on_token && !on_token(cur_tok)) break;
                break;
            }

            // A) Draft K tokens using blk.40 MTP!
            // First call fuses any pending exact-trunk KV sync pairs + (cur_tok, last_trunk_h)!
            int32_t draft_toks[3]{};
            int32_t sync_n = static_cast<int32_t>(pending_mtp_toks.size());
            ForwardResult mtp_out{};
            if (!model_.forward_mtp(pending_mtp_toks.data(),
                                    pending_mtp_h.data(),
                                    sync_n,
                                    mtp_pos,
                                    /*compute_logits=*/true,
                                    mtp_out,
                                    err_out)) {
                return false;
            }
            // Note: positions mtp_pos .. mtp_pos + sync_n - 1 are now exact in blk.40's KV!
            mtp_pos += sync_n;

            if (greedy) {
                draft_toks[0] = sampler.should_force_think_end()
                                    ? cfg.sampling.think_end_id
                                    : argmax_f32(mtp_out.logits, vocab_size);
            } else {
                sampler.compute_sparse_probs(mtp_out.logits, vocab_size, draft_probs[0]);
                draft_toks[0] = sample_from_sparse(draft_probs[0], sampler.rng());
            }

            // Additional chained MTP draft steps (k = 1 .. K - 1) using blk.40's own hidden state!
            if (K > 1) {
                std::memcpy(draft_h.data(),
                            mtp_out.h_nextn + static_cast<size_t>(sync_n - 1) * HCD,
                            HCD * sizeof(float));
                int32_t chain_pos = mtp_pos;
                for (int32_t k = 1; k < K; ++k) {
                    ForwardResult mtp_k{};
                    if (!model_.forward_mtp(&draft_toks[k - 1], draft_h.data(), 1, chain_pos,
                                            /*compute_logits=*/true, mtp_k, err_out)) {
                        return false;
                    }
                    ++chain_pos;
                    if (greedy) {
                        draft_toks[k] = sampler.should_force_think_end()
                                            ? cfg.sampling.think_end_id
                                            : argmax_f32(mtp_k.logits, vocab_size);
                    } else {
                        sampler.compute_sparse_probs(mtp_k.logits, vocab_size, draft_probs[k]);
                        draft_toks[k] = sample_from_sparse(draft_probs[k], sampler.rng());
                    }
                    if (k + 1 < K) {
                        std::memcpy(draft_h.data(), mtp_k.h_nextn, HCD * sizeof(float));
                    }
                }
            }

            // B) Batched backbone verification of [cur_tok, draft_toks[0..K-1]] (B = K + 1)!
            int32_t batch[4];
            batch[0] = cur_tok;
            for (int32_t k = 0; k < K; ++k) batch[k + 1] = draft_toks[k];

            const int32_t base_seq_len = model_.kv_cache().seq_len();
            const int32_t base_m2 = model_.prev_m2();
            const int32_t base_m1 = model_.prev_m1();

            ForwardResult ver_out{};
            if (!model_.forward_backbone(batch, K + 1, /*save_all_slots=*/true,
                                         /*logits_last_only=*/false, ver_out, err_out)) {
                return false;
            }
            ++stats_out.decode_steps;
            stats_out.mtp_drafted += K;

            // C) Lossless acceptance / rejection sampling
            int32_t accepted = 0;
            int32_t bonus_tok = -1;
            bool stop_hit = false;

            for (int32_t k = 0; k < K; ++k) {
                const float* target_logits = ver_out.logits + static_cast<size_t>(k) * vocab_size;
                int32_t d = draft_toks[k];

                if (greedy) {
                    int32_t target_tok = sampler.sample(target_logits, vocab_size);
                    if (target_tok == d) {
                        ++accepted;
                        if (is_stop_token(d, cfg.stop_tokens)) {
                            stop_hit = true;
                            break;
                        }
                    } else {
                        bonus_tok = target_tok;
                        break;
                    }
                } else {
                    sampler.compute_sparse_probs(target_logits, vocab_size, target_probs);
                    float p_d = sparse_prob_of(target_probs, d);
                    float q_d = sparse_prob_of(draft_probs[k], d);
                    float accept_prob = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : (p_d > 0.0f ? 1.0f : 0.0f);
                    std::uniform_real_distribution<float> u(0.0f, 1.0f);
                    if (u(sampler.rng()) <= accept_prob) {
                        sampler.accept_token(d);
                        ++accepted;
                        if (is_stop_token(d, cfg.stop_tokens)) {
                            stop_hit = true;
                            break;
                        }
                    } else {
                        // Sparse exact residual distribution: max(0, p(v) - q(v)) over <= top_k candidates!
                        residual_probs.clear();
                        float rsum = 0.0f;
                        for (const auto& e : target_probs) {
                            float diff = e.prob - sparse_prob_of(draft_probs[k], e.id);
                            if (diff > 0.0f) {
                                residual_probs.push_back({e.id, diff});
                                rsum += diff;
                            }
                        }
                        if (rsum > 0.0f) {
                            float rr = u(sampler.rng()) * rsum, cc = 0.0f;
                            bonus_tok = residual_probs.back().id;
                            for (const auto& e : residual_probs) {
                                cc += e.prob;
                                if (rr <= cc) { bonus_tok = e.id; break; }
                            }
                            sampler.accept_token(bonus_tok);
                        } else {
                            bonus_tok = sampler.sample(target_logits, vocab_size);
                        }
                        break;
                    }
                }
            }

            if (!stop_hit && accepted == K) {
                // All K drafts accepted! Sample bonus token from position K logits!
                bonus_tok = sampler.sample(ver_out.logits + static_cast<size_t>(K) * vocab_size, vocab_size);
            }

            stats_out.mtp_accepted += accepted;

            // D) O(1) Zero-Copy state commit!
            // Backbone consumed batch[0 .. accepted] (1 + accepted tokens).
            const int32_t n_consumed = 1 + accepted;
            int32_t new_m2 = base_m2;
            int32_t new_m1 = base_m1;
            for (int32_t i = 0; i < n_consumed; ++i) {
                new_m2 = new_m1;
                new_m1 = batch[i];
            }
            model_.commit_speculative(ver_out.out_slots[accepted], base_seq_len + n_consumed, new_m2, new_m1);
            model_.set_last_trunk_h(ver_out.h_nextn + static_cast<size_t>(accepted) * HCD);

            // Emit accepted draft tokens + bonus token
            bool abort = false;
            for (int32_t k = 0; k < accepted; ++k) {
                generated_out.push_back(draft_toks[k]);
                ++stats_out.generated_tokens;
                if (on_token && !on_token(draft_toks[k])) { abort = true; break; }
                if (is_stop_token(draft_toks[k], cfg.stop_tokens) || stats_out.generated_tokens >= cfg.max_tokens) {
                    abort = true;
                    break;
                }
            }
            if (abort || stop_hit) break;

            if (bonus_tok >= 0) {
                generated_out.push_back(bonus_tok);
                ++stats_out.generated_tokens;
                if (on_token && !on_token(bonus_tok)) break;
                if (is_stop_token(bonus_tok, cfg.stop_tokens) || stats_out.generated_tokens >= cfg.max_tokens) {
                    break;
                }
            }

            // E) Prepare fused exact-trunk MTP pairs for the next cycle!
            // Pair i (0 <= i < accepted) is (batch[i+1], h_trunk[i]);
            // Final pair is (bonus_tok, h_trunk[accepted])!
            pending_mtp_toks.clear();
            pending_mtp_h.resize(static_cast<size_t>(accepted + 1) * HCD);
            for (int32_t i = 0; i < accepted; ++i) {
                pending_mtp_toks.push_back(batch[i + 1]);
                std::memcpy(pending_mtp_h.data() + static_cast<size_t>(i) * HCD,
                            ver_out.h_nextn + static_cast<size_t>(i) * HCD,
                            HCD * sizeof(float));
            }
            pending_mtp_toks.push_back(bonus_tok);
            std::memcpy(pending_mtp_h.data() + static_cast<size_t>(accepted) * HCD,
                        ver_out.h_nextn + static_cast<size_t>(accepted) * HCD,
                        HCD * sizeof(float));

            cur_tok = bonus_tok;

            // F) Adaptive K controller (tuned for Wave 2B B=2/3/4 latency curve:
            //    - K=1 -> K=2 after 2 full accepts (p^2 filter keeps low-accept prose at K=1)
            //    - K=2 -> K=3 after 1 full accept (2/2 is already a p^2 filter -> locks K=3 on code!)
            //    - Immediate step-down on 0 accepted; step-down from K=3 after 2 consecutive <=1 accepts)
            if (cfg.adaptive_mtp && mtp_cap > 1) {
                if (accepted == K) {
                    streak_reject = 0;
                    if (cur_k < mtp_cap) {
                        const int32_t need = (cur_k == 1) ? 2 : 1;
                        if (++streak_full_accept >= need) {
                            ++cur_k;
                            streak_full_accept = 0;
                        }
                    }
                } else if (accepted == 0) {
                    streak_full_accept = 0;
                    streak_reject = 0;
                    if (cur_k > 1) --cur_k;
                } else if (cur_k >= 3 && accepted <= 1) {
                    streak_full_accept = 0;
                    if (++streak_reject >= 2) {
                        --cur_k;
                        streak_reject = 0;
                    }
                } else {
                    streak_full_accept = 0;
                    streak_reject = 0;
                }
            }
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    stats_out.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return true;
}

}  // namespace q4metal
