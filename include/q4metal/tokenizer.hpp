#pragma once

#include "q4metal/gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4metal {

struct ChatToolCall {
    std::string id;
    std::string name;
    // Key-value parameters (or raw JSON arguments string)
    std::vector<std::pair<std::string, std::string>> params;
    std::string raw_arguments_json;
};

struct ChatMessage {
    std::string role;               // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // Optional <think> content
    std::string tool_call_id;       // For role == "tool"
    std::vector<ChatToolCall> tool_calls;
};

struct ChatFormatOptions {
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    bool preserve_reasoning = false;  // Matches --no-reasoning-preserve
    std::vector<std::string> tools_json;  // Raw OpenAI function tool JSON strings
};

class Tokenizer {
public:
    Tokenizer() = default;

    // Loads vocabulary, token types, merges, and special IDs from a loaded GgufModel.
    bool load(const GgufModel& model, std::string* err_out = nullptr);

    // Encodes UTF-8 text into Qwen4 token IDs (matches tokenizer.ggml.pre = "qwen4").
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;

    // Decodes token ID(s) back to raw UTF-8 bytes.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Renders OpenAI chat messages + tool definitions into the Qwen4 ChatML string.
    std::string render_chat_prompt(
        const std::vector<ChatMessage>& messages,
        const ChatFormatOptions& opts = {}) const;

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }
    bool is_special(int32_t id) const;
    int32_t token_to_id(std::string_view tok) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_start_id() const { return tool_call_start_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    int32_t tool_response_start_id() const { return tool_response_start_id_; }
    int32_t tool_response_end_id() const { return tool_response_end_id_; }

private:
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    static std::string bytes_to_gpt2_unicode(std::string_view raw);
    static std::string gpt2_unicode_to_bytes(std::string_view encoded);

    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_decoded_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    // Merge table: key = "tokA tokB", value = rank (lower = higher priority)
    std::unordered_map<std::string, int32_t> merge_ranks_;

    // Control/special tokens sorted longest-first for greedy matching
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    bool ignore_merges_ = true;  // qwen4 sets ignore_merges = true

    int32_t eos_id_ = 248046;
    int32_t bos_id_ = 248044;
    int32_t pad_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t think_start_id_ = 248068;
    int32_t think_end_id_ = 248069;
    int32_t tool_call_start_id_ = 248058;
    int32_t tool_call_end_id_ = 248059;
    int32_t tool_response_start_id_ = 248066;
    int32_t tool_response_end_id_ = 248067;
};

}  // namespace q4metal
