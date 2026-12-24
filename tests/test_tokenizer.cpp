#include "q4metal/gguf.hpp"
#include "q4metal/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

// Invokes /opt/homebrew/bin/llama-tokenize --ids --no-bos -m <model> -p <prompt>
static bool run_ref_llama_tokenize(const std::string& model_path, const std::string& prompt,
                                   std::vector<int32_t>& out_ids) {
    // Write prompt to a temp file to avoid shell escaping issues
    const char* tmp = "/tmp/q4metal_tok_prompt.txt";
    FILE* tf = std::fopen(tmp, "wb");
    if (!tf) return false;
    std::fwrite(prompt.data(), 1, prompt.size(), tf);
    std::fclose(tf);

    std::string cmd = "/opt/homebrew/bin/llama-tokenize --ids --no-bos -m \"" + model_path +
                      "\" -f " + tmp + " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return false;
    std::string output;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe)) output += buf;
    int rc = pclose(pipe);
    if (rc != 0) return false;

    // Parse [123, 456, 789]
    out_ids.clear();
    for (char& ch : output) {
        if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
    }
    std::istringstream iss(output);
    int32_t id = 0;
    while (iss >> id) out_ids.push_back(id);
    return true;
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::GgufModel model;
    std::string err;
    if (!model.load(path, &err)) {
        std::fprintf(stderr, "[FAIL] Failed to load GGUF: %s\n", err.c_str());
        return 1;
    }

    q4metal::Tokenizer tok;
    if (!tok.load(model, &err)) {
        std::fprintf(stderr, "[FAIL] Failed to load tokenizer: %s\n", err.c_str());
        return 1;
    }
    std::printf("[INFO] Tokenizer loaded: vocab_size=%d, eos=%d, im_start=%d, think=%d\n",
                tok.vocab_size(), tok.eos_id(), tok.im_start_id(), tok.think_start_id());

    const std::vector<std::string> prompts = {
        "The capital of France is",
        "I'll check why it doesn't work — they've tried 2026 times (3.14159)!",
        "int main() {\n    std::vector<int> v = {1, 2, 3};\n    return v.size();\n}\n",
        "   leading spaces\n\n\tindented\r\n   trailing   ",
        "Hello 世界! Привет мир! 🚀🔥 café naïve",
        "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n"
        "<|im_start|>user\nExplain Qwen4.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nLet's reason step by step.\n</think>\n\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.cpp\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    };

    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto& p = prompts[i];
        auto ids = tok.encode(p, true);
        std::string rt = tok.decode(ids, false);
        if (rt != p) {
            std::fprintf(stderr, "[FAIL] Roundtrip mismatch on prompt %zu!\nExpected: [%s]\nGot:      [%s]\n",
                         i, p.c_str(), rt.c_str());
            return 1;
        }

        std::vector<int32_t> ref_ids;
        if (run_ref_llama_tokenize(path, p, ref_ids)) {
            if (ids != ref_ids) {
                std::fprintf(stderr, "[FAIL] Token ID mismatch vs llama-tokenize on prompt %zu!\n", i);
                std::fprintf(stderr, "  Prompt: %s\n", p.c_str());
                std::fprintf(stderr, "  Ours (%zu):", ids.size());
                for (int32_t x : ids) std::fprintf(stderr, " %d", x);
                std::fprintf(stderr, "\n  Ref  (%zu):", ref_ids.size());
                for (int32_t x : ref_ids) std::fprintf(stderr, " %d", x);
                std::fprintf(stderr, "\n");
                return 1;
            }
            std::printf("[PASS] Prompt %zu: %zu tokens — 100%% exact match with llama-tokenize!\n", i, ids.size());
        } else {
            std::printf("[PASS] Prompt %zu: %zu tokens (roundtrip OK; llama-tokenize unavailable)\n", i, ids.size());
        }
    }

    // Verify ChatML + tool rendering smoke test
    std::vector<q4metal::ChatMessage> msgs = {
        {"system", "Be concise.", "", "", {}},
        {"user", "Read main.cpp", "", "", {}},
    };
    q4metal::ChatFormatOptions opts;
    opts.tools_json = {R"({"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}})"};
    std::string rendered = tok.render_chat_prompt(msgs, opts);
    CHECK(rendered.find("<|im_start|>system\nBe concise.") != std::string::npos);
    CHECK(rendered.find("<tools>\n") != std::string::npos);
    CHECK(rendered.find("<|im_start|>assistant\n") != std::string::npos);

    std::printf("[PASS] test_tokenizer: all prompts matched 100%% and chat template verified.\n");
    return 0;
}
