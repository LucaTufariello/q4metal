#pragma once

#include "q4metal/model.hpp"
#include "q4metal/tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace q4metal {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_alias = "qwen4-35b-mtp";
    int32_t mtp_draft_max = 1;
    bool adaptive_mtp = true;
    int32_t reasoning_budget = 16384;
    bool preserve_reasoning = false;
    int32_t default_max_tokens = 8192;
};

// OpenAI-compatible HTTP/1.1 + SSE inference server tailored for OpenCode:
// - GET  /health
// - GET  /v1/models
// - POST /v1/chat/completions (streaming SSE + non-streaming, reasoning_content, tool_calls, prefix reuse)
// - POST /v1/completions
class OpenAIServer {
public:
    OpenAIServer(Qwen4ExpModel& model, const Tokenizer& tokenizer, const ServerConfig& cfg);
    ~OpenAIServer();

    // Starts listening and blocks until stop() is called (or SIGINT/SIGTERM).
    bool run(std::string* err_out = nullptr);
    void stop();

private:
    void handle_client(int client_fd);
    void handle_chat_completions(int client_fd, const std::string& body);
    void handle_completions(int client_fd, const std::string& body);

    Qwen4ExpModel& model_;
    const Tokenizer& tok_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    std::atomic<bool> stop_flag_{false};

    // Multi-turn prefix checkpoint caches for OpenCode tool loops:
    // - Turn-end checkpoint (slot 0): reused when preserve_reasoning=true or no <think> block was emitted.
    // - Prompt-end checkpoint (slot 1): reused when --no-reasoning-preserve strips <think> on turn 2+.
    std::vector<int32_t> cached_prefix_tokens_;
    int32_t cached_m2_ = -1;
    int32_t cached_m1_ = -1;

    std::vector<int32_t> cached_prompt_tokens_;
    int32_t cached_prompt_m2_ = -1;
    int32_t cached_prompt_m1_ = -1;
};

}  // namespace q4metal
