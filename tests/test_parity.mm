#include "q4metal/model.hpp"
#include "q4metal/speculative.hpp"
#include "q4metal/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::Qwen4ExpModel model;
    q4metal::ModelLoadOptions opts;
    opts.metallib_path = Q4METAL_METALLIB_PATH;
    opts.max_ctx = 8192;  // Fast startup for parity test
    opts.max_batch_tokens = 128;

    std::string err;
    std::printf("[INFO] Loading Qwen4-35B-A3B onto Apple M1 Pro...\n");
    CHECK(model.load(path, opts, &err));

    q4metal::Tokenizer tok;
    CHECK(tok.load(model.gguf(), &err));

    const std::string prompt = "The capital of France is";
    auto prompt_ids = tok.encode(prompt, true);
    std::printf("[INFO] Prompt (%zu tokens): \"%s\"\n", prompt_ids.size(), prompt.c_str());

    q4metal::SpeculativeDecoder dec(model);

    // 1. Run greedy decode with MTP OFF (baseline)
    q4metal::GenerateConfig cfg0;
    cfg0.max_tokens = 32;
    cfg0.mtp_draft_max = 0;
    cfg0.sampling.temperature = 0.0f;
    cfg0.stop_tokens = {tok.eos_id(), tok.im_end_id()};

    std::vector<int32_t> out0;
    q4metal::GenerateStats st0{};
    CHECK(dec.generate(prompt_ids, cfg0, out0, st0, nullptr, &err));
    std::string text0 = tok.decode(out0, false);
    std::printf("\n[MTP=0] prefill=%.1f tok/s (%.1f ms) | decode=%.2f tok/s (%.1f ms, %d toks)\n",
                st0.prefill_tok_s(), st0.prefill_ms, st0.decode_tok_s(), st0.decode_ms, st0.generated_tokens);
    std::printf("[MTP=0] Output: %s\n", text0.c_str());
    std::printf("[MTP=0] Token IDs:");
    for (int32_t id : out0) std::printf(" %d", id);
    std::printf("\n");

    // 2. Run greedy decode with MTP K=1 (lossless check!)
    model.reset_state();
    q4metal::GenerateConfig cfg1 = cfg0;
    cfg1.mtp_draft_max = 1;
    cfg1.adaptive_mtp = false;

    std::vector<int32_t> out1;
    q4metal::GenerateStats st1{};
    CHECK(dec.generate(prompt_ids, cfg1, out1, st1, nullptr, &err));
    std::printf("\n[MTP=1] prefill=%.1f tok/s (%.1f ms) | decode=%.2f tok/s (%.1f ms, %d toks) | accept=%.1f%% (%d/%d)\n",
                st1.prefill_tok_s(), st1.prefill_ms, st1.decode_tok_s(), st1.decode_ms, st1.generated_tokens,
                st1.mtp_accept_rate(), st1.mtp_accepted, st1.mtp_drafted);
    if (out1 != out0) {
        std::fprintf(stderr, "[FAIL] MTP=1 greedy tokens diverged from MTP=0!\n");
        std::fprintf(stderr, "  MTP=1:");
        for (int32_t id : out1) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
        return 1;
    }
    std::printf("[PASS] MTP=1 produced 100%% IDENTICAL tokens to MTP=0!\n");

    // 3. Run greedy decode with adaptive chained MTP K=2 (lossless check!)
    model.reset_state();
    q4metal::GenerateConfig cfg2 = cfg0;
    cfg2.mtp_draft_max = 2;
    cfg2.adaptive_mtp = true;

    std::vector<int32_t> out2;
    q4metal::GenerateStats st2{};
    CHECK(dec.generate(prompt_ids, cfg2, out2, st2, nullptr, &err));
    std::printf("\n[MTP=2] prefill=%.1f tok/s (%.1f ms) | decode=%.2f tok/s (%.1f ms, %d toks) | accept=%.1f%% (%d/%d)\n",
                st2.prefill_tok_s(), st2.prefill_ms, st2.decode_tok_s(), st2.decode_ms, st2.generated_tokens,
                st2.mtp_accept_rate(), st2.mtp_accepted, st2.mtp_drafted);
    if (out2 != out0) {
        std::fprintf(stderr, "[FAIL] MTP=2 greedy tokens diverged from MTP=0!\n");
        std::fprintf(stderr, "  MTP=2:");
        for (int32_t id : out2) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
        return 1;
    }
    std::printf("[PASS] MTP=2 produced 100%% IDENTICAL tokens to MTP=0!\n");

    auto ple_st = model.ple_streamer().stats();
    std::printf("\n[PLE ] lookups=%llu, cache_hits=%llu (%.1f%%), nvme_reads=%llu, total_wait=%.2f ms\n",
                (unsigned long long)ple_st.total_row_lookups,
                (unsigned long long)ple_st.cache_hits,
                ple_st.total_row_lookups ? (100.0 * ple_st.cache_hits / ple_st.total_row_lookups) : 0.0,
                (unsigned long long)ple_st.nvme_reads,
                ple_st.total_wait_ms);

    return 0;
}
