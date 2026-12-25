#include "q4metal/model.hpp"
#include "q4metal/server.hpp"
#include "q4metal/speculative.hpp"
#include "q4metal/tokenizer.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

q4metal::OpenAIServer* g_server = nullptr;

void handle_sigint(int) {
    if (g_server) g_server->stop();
}

std::string default_metallib_path(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path exe = fs::weakly_canonical(fs::path(argv0), ec);
    if (!ec) {
        fs::path beside = exe.parent_path() / "q4metal.metallib";
        if (fs::exists(beside, ec)) return beside.string();
    }
#ifdef Q4METAL_DEFAULT_METALLIB
    if (fs::exists(Q4METAL_DEFAULT_METALLIB, ec)) return Q4METAL_DEFAULT_METALLIB;
#endif
    return "q4metal.metallib";
}

void print_usage() {
    std::printf(
        "q4metal — Native Apple M1 Pro Metal Engine for Qwen4-35B-A3B\n\n"
        "Usage:\n"
        "  q4metal serve  -m <shard1.gguf> [options]   Start OpenAI/OpenCode HTTP+SSE server\n"
        "  q4metal bench  -m <shard1.gguf> [options]   Run prefill & decode benchmark\n"
        "  q4metal verify -m <shard1.gguf> [options]   Run greedy verification prompt\n\n"
        "Options:\n"
        "  -m, --model <path>          Path to Shard 1 GGUF (auto-discovers Shard 2 PLE)\n"
        "  --metallib <path>           Path to q4metal.metallib (auto-detected by default)\n"
        "  --alias <name>              Model alias for /v1/models (default: qwen4-35b-mtp)\n"
        "  --host <ip>                 Bind address (default: 127.0.0.1)\n"
        "  --port <port>               Bind port (default: 8080)\n"
        "  --ctx-size <n>              Max QSA context size (default: 65536)\n"
        "  --mtp-max <0..3>            Max MTP draft tokens (default: 1; 0 disables MTP)\n"
        "  --no-adaptive-mtp           Keep fixed MTP draft length instead of adaptive\n"
        "  --draft-head <q4_0|q8_0>    MTP draft LM head quant (default: q4_0)\n"
        "  --bn16-max-tok <n>          Use BN=16 grouped MoE GU when n_tok <= n (default: 0)\n"
        "  --reasoning-budget <n>      Max tokens inside <think> (default: 16384; -1 unlimited)\n"
        "  --preserve-reasoning        Keep past assistant <think> blocks in history\n"
        "  --no-reasoning-preserve     Drop past assistant <think> blocks (default)\n"
        "  --ple-cache-mb <n>          Hot-n-gram PLE RAM LRU cache in MB (default: 64)\n"
        "  --no-warmup                 Skip startup warm-up pass (serve/verify/bench)\n"
        "  -p, --prompt <text>         Prompt text (verify) or prompt token count (bench, default 512)\n"
        "  -n, --n-predict <n>         Tokens to generate (default: 128 bench / 64 verify)\n"
    );
}

void warmup_model(q4metal::Qwen4ExpModel& model,
                  const q4metal::Tokenizer& tok,
                  const q4metal::ServerConfig& scfg) {
    std::string werr;
    q4metal::SpeculativeDecoder dec(model);
    q4metal::GenerateConfig wcfg;
    wcfg.max_tokens = 4;
    wcfg.mtp_draft_max = scfg.mtp_draft_max;
    wcfg.adaptive_mtp = scfg.adaptive_mtp;
    wcfg.sampling.temperature = 0.0f;
    std::vector<int32_t> wout;
    q4metal::GenerateStats wst{};
    auto tiny = tok.encode("Warmup.", true);
    if (tiny.empty()) tiny.push_back(tok.bos_id());
    dec.generate(tiny, wcfg, wout, wst, nullptr, &werr);
    model.reset_state();
    model.ple_streamer().reset_stats();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string mode = argv[1];
    if (mode == "-h" || mode == "--help") {
        print_usage();
        return 0;
    }

    std::string model_path;
    q4metal::ModelLoadOptions lopts;
    lopts.metallib_path = default_metallib_path(argv[0]);
    lopts.max_ctx = 65536;
    lopts.max_batch_tokens = 1024;
    lopts.num_state_slots = 4;
    lopts.ple_cache_mb = 64;

    q4metal::ServerConfig scfg;
    std::string prompt_arg;
    bool do_warmup = true;
    int32_t n_predict = (mode == "bench") ? 128 : 64;
    int32_t bench_prompt_len = 512;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string v;
        if ((a == "-m" || a == "--model") && next_val(v)) model_path = v;
        else if (a == "--metallib" && next_val(v)) lopts.metallib_path = v;
        else if (a == "--alias" && next_val(v)) scfg.model_alias = v;
        else if (a == "--host" && next_val(v)) scfg.host = v;
        else if (a == "--port" && next_val(v)) scfg.port = std::atoi(v.c_str());
        else if (a == "--ctx-size" && next_val(v)) lopts.max_ctx = std::atoi(v.c_str());
        else if (a == "--mtp-max" && next_val(v)) scfg.mtp_draft_max = std::atoi(v.c_str());
        else if (a == "--no-adaptive-mtp") scfg.adaptive_mtp = false;
        else if (a == "--draft-head" && next_val(v)) {
            if (v == "q4_0") lopts.use_q4_draft_head = true;
            else if (v == "q8_0") lopts.use_q4_draft_head = false;
            else {
                std::fprintf(stderr, "Invalid --draft-head value: %s (expected q4_0 or q8_0)\n", v.c_str());
                return 1;
            }
        }
        else if (a == "--bn16-max-tok" && next_val(v)) lopts.grouped_gu_bn16_max_tok = std::atoi(v.c_str());
        else if (a == "--reasoning-budget" && next_val(v)) scfg.reasoning_budget = std::atoi(v.c_str());
        else if (a == "--preserve-reasoning") scfg.preserve_reasoning = true;
        else if (a == "--no-reasoning-preserve") scfg.preserve_reasoning = false;
        else if (a == "--ple-cache-mb" && next_val(v)) lopts.ple_cache_mb = static_cast<size_t>(std::atoll(v.c_str()));
        else if (a == "--no-warmup") do_warmup = false;
        else if ((a == "-p" || a == "--prompt") && next_val(v)) {
            if (mode == "bench") bench_prompt_len = std::atoi(v.c_str());
            else prompt_arg = v;
        }
        else if ((a == "-n" || a == "--n-predict") && next_val(v)) n_predict = std::atoi(v.c_str());
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: -m <shard1.gguf> is required.\n");
        return 1;
    }
    lopts.enable_mtp = (scfg.mtp_draft_max > 0);

    q4metal::Qwen4ExpModel model;
    std::string err;
    std::printf("[q4metal] Loading model: %s\n", model_path.c_str());
    if (!model.load(model_path, lopts, &err)) {
        std::fprintf(stderr, "[q4metal] Load error: %s\n", err.c_str());
        return 1;
    }
    q4metal::Tokenizer tok;
    if (!tok.load(model.gguf(), &err)) {
        std::fprintf(stderr, "[q4metal] Tokenizer error: %s\n", err.c_str());
        return 1;
    }

    auto dev = model.metal().device_info();
    std::printf("[q4metal] Ready on %s: GPU alloc = %.2f GB / %.2f GB limit (ctx=%d, Shard 2 F_NOCACHE = 0 MB mapped)\n",
                dev.name.c_str(),
                dev.current_allocated_bytes / 1e9,
                dev.recommended_max_working_set / 1e9,
                lopts.max_ctx);

    if (mode == "serve") {
        if (do_warmup) {
            std::printf("[q4metal] Warming up Shard 1 pages...\n");
            std::fflush(stdout);
            warmup_model(model, tok, scfg);
        }
        q4metal::OpenAIServer server(model, tok, scfg);
        g_server = &server;
        std::signal(SIGINT, handle_sigint);
        std::signal(SIGTERM, handle_sigint);
        if (!server.run(&err)) {
            std::fprintf(stderr, "[q4metal] Server error: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    if (mode == "verify") {
        if (do_warmup) {
            warmup_model(model, tok, scfg);
        }
        if (prompt_arg.empty()) prompt_arg = "The capital of France is";
        auto ids = tok.encode(prompt_arg, true);
        q4metal::SpeculativeDecoder dec(model);
        q4metal::GenerateConfig gcfg;
        gcfg.max_tokens = n_predict;
        gcfg.mtp_draft_max = scfg.mtp_draft_max;
        gcfg.adaptive_mtp = scfg.adaptive_mtp;
        gcfg.sampling.temperature = 0.0f;
        gcfg.stop_tokens = {tok.eos_id(), tok.im_end_id()};

        std::vector<int32_t> out;
        q4metal::GenerateStats st{};
        std::printf("%s", prompt_arg.c_str());
        std::fflush(stdout);
        auto cb = [&](int32_t tid) -> bool {
            std::printf("%s", tok.decode_token(tid, false).c_str());
            std::fflush(stdout);
            return true;
        };
        if (!dec.generate(ids, gcfg, out, st, cb, &err)) {
            std::fprintf(stderr, "\n[q4metal] Generate error: %s\n", err.c_str());
            return 1;
        }
        std::printf("\n\n[STATS] prefill=%d toks (%.1f tok/s, %.1f ms) | decode=%d toks (%.2f tok/s, %.1f ms) | mtp=%.1f%% (%d/%d)\n",
                    st.prompt_tokens, st.prefill_tok_s(), st.prefill_ms,
                    st.generated_tokens, st.decode_tok_s(), st.decode_ms,
                    st.mtp_accept_rate(), st.mtp_accepted, st.mtp_drafted);
        return 0;
    }

    if (mode == "bench") {
        // Build a realistic code prompt of `bench_prompt_len` tokens
        std::string seed_code =
            "<|im_start|>system\nYou are an expert C++20 and Metal GPU systems engineer.<|im_end|>\n"
            "<|im_start|>user\nOptimize the following Metal compute kernel for Apple M1 Pro unified memory:\n"
            "```cpp\n"
            "kernel void matvec(device const float* W, device const float* x, device float* y, uint gid [[thread_position_in_grid]]) {\n"
            "    float sum = 0.0f;\n"
            "    for (uint i = 0; i < 2048; ++i) sum += W[gid * 2048 + i] * x[i];\n"
            "    y[gid] = sum;\n"
            "}\n```\n";
        std::string filler =
            "Explain how SIMDgroup reductions, 16-bit half4 packing, and unified memory coalescing improve bandwidth.\n";
        auto prompt_ids = tok.encode(seed_code, true);
        auto filler_ids = tok.encode(filler, false);
        while (static_cast<int32_t>(prompt_ids.size()) < bench_prompt_len) {
            prompt_ids.insert(prompt_ids.end(), filler_ids.begin(), filler_ids.end());
        }
        prompt_ids.resize(static_cast<size_t>(bench_prompt_len));
        auto end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n", true);
        prompt_ids.insert(prompt_ids.end(), end_ids.begin(), end_ids.end());

        // Warmup 1 short pass so Shard 1 pages are resident in unified memory
        if (do_warmup) {
            warmup_model(model, tok, scfg);
        } else {
            model.reset_state();
            model.ple_streamer().reset_stats();
        }

        q4metal::SpeculativeDecoder dec(model);
        q4metal::GenerateConfig gcfg;
        gcfg.max_tokens = n_predict;
        gcfg.mtp_draft_max = scfg.mtp_draft_max;
        gcfg.adaptive_mtp = scfg.adaptive_mtp;
        gcfg.sampling.temperature = 0.0f;
        gcfg.stop_tokens = {tok.eos_id(), tok.im_end_id()};

        std::vector<int32_t> out;
        q4metal::GenerateStats st{};
        if (!dec.generate(prompt_ids, gcfg, out, st, nullptr, &err)) {
            std::fprintf(stderr, "[q4metal] Bench error: %s\n", err.c_str());
            return 1;
        }

        auto ple_st = model.ple_streamer().stats();
        std::printf("[BENCH] prompt=%d toks | prefill=%.2f tok/s (%.1f ms)\n",
                    st.prompt_tokens, st.prefill_tok_s(), st.prefill_ms);
        std::printf("[BENCH] gen=%d toks (mtp_max=%d) | decode=%.2f tok/s (%.1f ms) | mtp_accept=%.1f%% (%d/%d)\n",
                    st.generated_tokens, scfg.mtp_draft_max, st.decode_tok_s(), st.decode_ms,
                    st.mtp_accept_rate(), st.mtp_accepted, st.mtp_drafted);
        std::printf("[PLE  ] lookups=%llu | cache_hits=%llu (%.1f%%) | nvme_reads=%llu | wait=%.2f ms\n",
                    (unsigned long long)ple_st.total_row_lookups,
                    (unsigned long long)ple_st.cache_hits,
                    ple_st.total_row_lookups ? (100.0 * ple_st.cache_hits / ple_st.total_row_lookups) : 0.0,
                    (unsigned long long)ple_st.nvme_reads,
                    ple_st.total_wait_ms);
        return 0;
    }

    print_usage();
    return 1;
}
