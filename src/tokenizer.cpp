#include "q4metal/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <limits>
#include <queue>
#include <sstream>

namespace q4metal {

namespace {

// Standard GPT-2 byte <-> unicode codepoint bijection
struct ByteUnicodeTable {
    std::array<std::string, 256> byte_to_utf8;
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteUnicodeTable() {
        std::array<bool, 256> is_direct{};
        for (int b = 33; b <= 126; ++b) is_direct[b] = true;
        for (int b = 161; b <= 172; ++b) is_direct[b] = true;
        for (int b = 174; b <= 255; ++b) is_direct[b] = true;

        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
            // Encode cp as UTF-8
            std::string u;
            if (cp < 0x80) {
                u.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                u.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                u.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                u.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                u.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            byte_to_utf8[b] = std::move(u);
        }
    }
};

const ByteUnicodeTable& byte_table() {
    static const ByteUnicodeTable tbl;
    return tbl;
}

// Decode one UTF-8 codepoint starting at text[pos], advancing pos.
uint32_t next_utf8_cp(std::string_view text, size_t& pos) {
    uint8_t c0 = static_cast<uint8_t>(text[pos]);
    if (c0 < 0x80) {
        pos += 1;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < text.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(text[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < text.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) |
                      ((static_cast<uint8_t>(text[pos + 1]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(text[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < text.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) |
                      ((static_cast<uint8_t>(text[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<uint8_t>(text[pos + 2]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(text[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c0;
}

bool is_unicode_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return false;
}

bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    // Common Unicode decimal/numeric ranges
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

bool is_unicode_mark(uint32_t cp) {
    if (cp >= 0x0300 && cp <= 0x036F) return true;  // Combining Diacritical Marks
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return true;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return true;
    if (cp >= 0x20D0 && cp <= 0x20FF) return true;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return true;  // Variation Selectors
    if (cp >= 0xFE20 && cp <= 0xFE2F) return true;
    return false;
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (cp == 0x00AA || cp == 0x00B5 || cp == 0x00BA) return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x02C1)) return true;
    if (cp >= 0x0370 && cp <= 0x052F) return true;  // Greek, Cyrillic
    if (cp >= 0x0531 && cp <= 0x0587) return true;  // Armenian
    if (cp >= 0x05D0 && cp <= 0x05EA) return true;  // Hebrew
    if (cp >= 0x0620 && cp <= 0x064A) return true;  // Arabic
    if (cp >= 0x0904 && cp <= 0x0939) return true;  // Devanagari
    if (cp >= 0x3041 && cp <= 0x3096) return true;  // Hiragana
    if (cp >= 0x30A1 && cp <= 0x30FA) return true;  // Katakana
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;  // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;  // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;  // CJK Compatibility
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;  // Fullwidth A-Z
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;  // Fullwidth a-z
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;// CJK Ext B+
    return false;
}

// Hand-coded scanner matching Qwen3.5 / Qwen4 regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> pretokenize_qwen4(std::string_view text) {
    struct CpInfo {
        uint32_t cp;
        size_t start;
        size_t end;
    };
    std::vector<CpInfo> cps;
    cps.reserve(text.size());
    size_t p = 0;
    while (p < text.size()) {
        size_t s = p;
        uint32_t cp = next_utf8_cp(text, p);
        cps.push_back({cp, s, p});
    }

    auto to_lower_ascii = [](uint32_t c) -> uint32_t {
        return (c >= 'A' && c <= 'Z') ? (c + 32) : c;
    };
    auto is_lm = [](uint32_t c) { return is_unicode_letter(c) || is_unicode_mark(c); };
    auto is_rn = [](uint32_t c) { return c == '\r' || c == '\n'; };

    std::vector<std::string_view> chunks;
    size_t i = 0;
    const size_t n = cps.size();

    while (i < n) {
        size_t start_idx = i;
        uint32_t c0 = cps[i].cp;

        // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1 < n) {
            uint32_t c1 = to_lower_ascii(cps[i + 1].cp);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                i += 2;
                chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
                continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = to_lower_ascii(cps[i + 2].cp);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
                    continue;
                }
            }
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_lm(c0)) {
            ++i;
            while (i < n && is_lm(cps[i].cp)) ++i;
            chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
            continue;
        }
        if (!is_rn(c0) && !is_unicode_letter(c0) && !is_unicode_number(c0) &&
            i + 1 < n && is_lm(cps[i + 1].cp)) {
            i += 2;
            while (i < n && is_lm(cps[i].cp)) ++i;
            chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
            continue;
        }

        // Alt 3: \p{N} (single digit!)
        if (is_unicode_number(c0)) {
            ++i;
            chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
            continue;
        }

        // Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t j = i;
            if (cps[j].cp == ' ' && j + 1 < n) {
                uint32_t c1 = cps[j + 1].cp;
                if (!is_unicode_space(c1) && !is_lm(c1) && !is_unicode_number(c1)) {
                    ++j;
                }
            }
            if (j < n && !is_unicode_space(cps[j].cp) && !is_lm(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
                ++j;
                while (j < n && !is_unicode_space(cps[j].cp) && !is_lm(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
                    ++j;
                }
                while (j < n && is_rn(cps[j].cp)) ++j;
                i = j;
                chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
                continue;
            }
        }

        // Alt 5: \s*[\r\n]+
        if (is_unicode_space(c0)) {
            size_t last_rn = n;
            size_t j = i;
            while (j < n && is_unicode_space(cps[j].cp)) {
                if (is_rn(cps[j].cp)) last_rn = j;
                ++j;
            }
            if (last_rn != n) {
                i = last_rn + 1;
                chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
                continue;
            }

            // Alt 6: \s+(?!\S) -> all spaces except the last one if followed by non-space!
            if (j < n) {
                // Followed by non-space at j
                if (j - i > 1) {
                    i = j - 1;
                } else {
                    i = j;
                }
            } else {
                // At end of string: consume all trailing whitespace
                i = j;
            }
            chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
            continue;
        }

        // Fallback: single codepoint
        ++i;
        chunks.push_back(text.substr(cps[start_idx].start, cps[i - 1].end - cps[start_idx].start));
    }

    return chunks;
}

}  // namespace

std::string Tokenizer::bytes_to_gpt2_unicode(std::string_view raw) {
    const auto& tbl = byte_table();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        out += tbl.byte_to_utf8[b];
    }
    return out;
}

std::string Tokenizer::gpt2_unicode_to_bytes(std::string_view encoded) {
    const auto& tbl = byte_table();
    std::string out;
    out.reserve(encoded.size());
    size_t pos = 0;
    while (pos < encoded.size()) {
        size_t s = pos;
        uint32_t cp = next_utf8_cp(encoded, pos);
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(encoded.substr(s, pos - s));
        }
    }
    return out;
}

bool Tokenizer::load(const GgufModel& model, std::string* err_out) {
    const auto* tokens_kv = model.find_kv("tokenizer.ggml.tokens");
    const auto* merges_kv = model.find_kv("tokenizer.ggml.merges");
    const auto* types_kv  = model.find_kv("tokenizer.ggml.token_type");

    if (!tokens_kv || tokens_kv->arr_str.empty()) {
        if (err_out) *err_out = "Missing tokenizer.ggml.tokens in GGUF";
        return false;
    }

    id_to_token_ = tokens_kv->arr_str;
    const size_t n_vocab = id_to_token_.size();
    token_types_.assign(n_vocab, 1);
    if (types_kv && types_kv->arr_i32.size() == n_vocab) {
        token_types_ = types_kv->arr_i32;
    }

    token_to_id_.clear();
    token_to_id_.reserve(n_vocab * 2);
    id_to_decoded_.resize(n_vocab);
    special_tokens_.clear();

    for (size_t i = 0; i < n_vocab; ++i) {
        const auto& tok = id_to_token_[i];
        token_to_id_[tok] = static_cast<int32_t>(i);
        if (token_types_[i] == 3) {
            // Control/special token: literal text
            id_to_decoded_[i] = tok;
            special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
        } else if (token_types_[i] == 5) {
            // Unused / padding token
            id_to_decoded_[i].clear();
        } else {
            id_to_decoded_[i] = gpt2_unicode_to_bytes(tok);
        }
    }

    // Longest-first for greedy special token matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    if (merges_kv) {
        merge_ranks_.reserve(merges_kv->arr_str.size() * 2);
        for (size_t i = 0; i < merges_kv->arr_str.size(); ++i) {
            merge_ranks_[merges_kv->arr_str[i]] = static_cast<int32_t>(i);
        }
    }

    if (const auto* pre = model.find_kv("tokenizer.ggml.pre")) {
        ignore_merges_ = (pre->as_string() == "qwen4");
    }

    auto resolve = [&](const char* name, int32_t fallback) -> int32_t {
        int32_t id = token_to_id(name);
        return id >= 0 ? id : fallback;
    };

    if (const auto* v = model.find_kv("tokenizer.ggml.eos_token_id")) eos_id_ = static_cast<int32_t>(v->as_i64(248046));
    if (const auto* v = model.find_kv("tokenizer.ggml.bos_token_id")) bos_id_ = static_cast<int32_t>(v->as_i64(248044));
    if (const auto* v = model.find_kv("tokenizer.ggml.padding_token_id")) pad_id_ = static_cast<int32_t>(v->as_i64(248044));

    im_start_id_            = resolve("<|im_start|>", 248045);
    im_end_id_              = resolve("<|im_end|>", 248046);
    think_start_id_         = resolve("<think>", 248068);
    think_end_id_           = resolve("</think>", 248069);
    tool_call_start_id_     = resolve("<tool_call>", 248058);
    tool_call_end_id_       = resolve("</tool_call>", 248059);
    tool_response_start_id_ = resolve("<tool_response>", 248066);
    tool_response_end_id_   = resolve("</tool_response>", 248067);

    return true;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
    return token_types_[static_cast<size_t>(id)] != 1;
}

int32_t Tokenizer::token_to_id(std::string_view tok) const {
    auto it = token_to_id_.find(std::string(tok));
    return it == token_to_id_.end() ? -1 : it->second;
}

void Tokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    std::string word = bytes_to_gpt2_unicode(chunk);

    // qwen4 sets ignore_merges = true: emit whole pre-tokenized piece directly if in vocab!
    if (ignore_merges_) {
        auto it = token_to_id_.find(word);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Split into individual GPT-2 UTF-8 symbols (each representing 1 raw byte)
    struct Node {
        size_t pos;
        size_t len;
        int prev;
        int next;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(chunk.size());
    size_t p = 0;
    while (p < word.size()) {
        size_t s = p;
        next_utf8_cp(word, p);
        int idx = static_cast<int>(nodes.size());
        nodes.push_back({s, p - s, idx - 1, idx + 1, true});
    }
    if (nodes.empty()) return;
    nodes.back().next = -1;

    struct MergeCand {
        int32_t rank;
        int left;
        int right;
        size_t left_len;
        size_t right_len;
        bool operator>(const MergeCand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };

    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
    std::string pair_key;
    pair_key.reserve(64);

    auto try_push = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        pair_key.clear();
        pair_key.append(word, nodes[l].pos, nodes[l].len);
        pair_key.push_back(' ');
        pair_key.append(word, nodes[r].pos, nodes[r].len);
        auto it = merge_ranks_.find(pair_key);
        if (it != merge_ranks_.end()) {
            pq.push({it->second, l, r, nodes[l].len, nodes[r].len});
        }
    };

    for (int i = 0; i + 1 < static_cast<int>(nodes.size()); ++i) {
        try_push(i, i + 1);
    }

    while (!pq.empty()) {
        MergeCand c = pq.top();
        pq.pop();
        if (!nodes[c.left].alive || !nodes[c.right].alive) continue;
        if (nodes[c.left].next != c.right) continue;
        if (nodes[c.left].len != c.left_len || nodes[c.right].len != c.right_len) continue;

        // Merge right into left
        nodes[c.left].len += nodes[c.right].len;
        nodes[c.left].next = nodes[c.right].next;
        nodes[c.right].alive = false;
        if (nodes[c.left].next >= 0) {
            nodes[nodes[c.left].next].prev = c.left;
        }

        try_push(nodes[c.left].prev, c.left);
        try_push(c.left, nodes[c.left].next);
    }

    for (int idx = 0; idx >= 0; idx = nodes[idx].next) {
        if (!nodes[idx].alive) continue;
        std::string sym(word.substr(nodes[idx].pos, nodes[idx].len));
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;
    ids.reserve(text.size() / 3 + 8);

    auto encode_plain = [&](std::string_view seg) {
        if (seg.empty()) return;
        auto chunks = pretokenize_qwen4(seg);
        for (auto ch : chunks) {
            bpe_encode_chunk(ch, ids);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(text);
        return ids;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& [st, sid] : special_tokens_) {
                if (pos + st.size() <= text.size() &&
                    text.compare(pos, st.size(), st) == 0) {
                    matched_id = sid;
                    matched_len = st.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            encode_plain(text.substr(plain_start, pos - plain_start));
            ids.push_back(matched_id);
            pos += matched_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    encode_plain(text.substr(plain_start));
    return ids;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_decoded_.size()) return {};
    if (skip_special && is_special(id)) return {};
    return id_to_decoded_[static_cast<size_t>(id)];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        if (id < 0 || static_cast<size_t>(id) >= id_to_decoded_.size()) continue;
        if (skip_special && is_special(id)) continue;
        out += id_to_decoded_[static_cast<size_t>(id)];
    }
    return out;
}

std::string Tokenizer::render_chat_prompt(
    const std::vector<ChatMessage>& messages,
    const ChatFormatOptions& opts) const {
    std::ostringstream oss;

    // Determine index of last user message for --no-reasoning-preserve behavior
    int last_user_idx = -1;
    for (int i = static_cast<int>(messages.size()) - 1; i >= 0; --i) {
        if (messages[i].role == "user") {
            last_user_idx = i;
            break;
        }
    }

    size_t start_idx = 0;
    bool has_system = (!messages.empty() && messages[0].role == "system");
    if (has_system || !opts.tools_json.empty()) {
        oss << "<|im_start|>system\n";
        if (has_system) {
            oss << messages[0].content;
            start_idx = 1;
        }
        if (!opts.tools_json.empty()) {
            if (has_system && !messages[0].content.empty()) oss << "\n\n";
            oss << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                << "You are provided with function signatures within <tools></tools> XML tags:\n"
                << "<tools>\n";
            for (const auto& tj : opts.tools_json) {
                oss << tj << "\n";
            }
            oss << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                << "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        }
        oss << "<|im_end|>\n";
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            oss << "<|im_start|>user\n" << m.content << "<|im_end|>\n";
        } else if (m.role == "assistant") {
            oss << "<|im_start|>assistant\n";
            bool keep_reasoning = opts.preserve_reasoning || (static_cast<int>(i) > last_user_idx);
            if (keep_reasoning && !m.reasoning_content.empty()) {
                oss << "<think>\n" << m.reasoning_content << "\n</think>\n\n";
            }
            oss << m.content;
            for (size_t tc_i = 0; tc_i < m.tool_calls.size(); ++tc_i) {
                const auto& tc = m.tool_calls[tc_i];
                if (!m.content.empty() || tc_i > 0) oss << "\n";
                oss << "<tool_call>\n<function=" << tc.name << ">\n";
                for (const auto& [k, v] : tc.params) {
                    oss << "<parameter=" << k << ">\n" << v << "\n</parameter>\n";
                }
                oss << "</function>\n</tool_call>";
            }
            oss << "<|im_end|>\n";
        } else if (m.role == "tool") {
            // Group consecutive tool responses into a single user turn per Qwen4 template
            if (i == start_idx || messages[i - 1].role != "tool") {
                oss << "<|im_start|>user";
            }
            oss << "\n<tool_response>\n" << m.content << "\n</tool_response>";
            if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                oss << "<|im_end|>\n";
            }
        }
    }

    if (opts.add_generation_prompt) {
        oss << "<|im_start|>assistant\n";
        if (!opts.enable_thinking) {
            oss << "<think>\n\n</think>\n\n";
        }
    }

    return oss.str();
}

}  // namespace q4metal
