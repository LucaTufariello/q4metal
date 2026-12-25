#include "q4metal/server.hpp"
#include "q4metal/speculative.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include <variant>
#include <vector>

namespace q4metal {

namespace {

// ============================================================================
// Minimal Zero-Dependency RFC-8259 JSON Value / Parser / Serializer
// ============================================================================
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    const Json* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }

    std::string str_or(const std::string& k, const std::string& def = "") const {
        const Json* v = get(k);
        return (v && v->is_string()) ? v->str : def;
    }
    double num_or(const std::string& k, double def) const {
        const Json* v = get(k);
        return (v && v->is_number()) ? v->num : def;
    }
    bool bool_or(const std::string& k, bool def) const {
        const Json* v = get(k);
        return (v && v->is_bool()) ? v->b : def;
    }
};

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string json_dump(const Json& j) {
    switch (j.type) {
        case Json::Null:   return "null";
        case Json::Bool:   return j.b ? "true" : "false";
        case Json::Number: {
            char buf[64];
            if (j.num == static_cast<double>(static_cast<int64_t>(j.num)) &&
                j.num >= -9e15 && j.num <= 9e15) {
                std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(j.num));
            } else {
                std::snprintf(buf, sizeof(buf), "%.10g", j.num);
            }
            return buf;
        }
        case Json::String: return json_escape(j.str);
        case Json::Array: {
            std::string out = "[";
            for (size_t i = 0; i < j.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_dump(j.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case Json::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& [k, v] : j.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape(k);
                out.push_back(':');
                out += json_dump(v);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    bool parse(Json& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp < 0x80) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            dst.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            dst.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            dst.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(10 + c - 'A');
            else return false;
        }
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(Json& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            out.type = Json::String;
            return parse_string(out.str);
        }
        if (c == '{') {
            out.type = Json::Object;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                Json val;
                if (!parse_val(val)) return false;
                out.obj[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = Json::Array;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < s_.size()) {
                Json elem;
                if (!parse_val(elem)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0) { out.type = Json::Bool; out.b = true; pos_ += 4; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { out.type = Json::Bool; out.b = false; pos_ += 5; return true; }
        if (s_.compare(pos_, 4, "null") == 0) { out.type = Json::Null; pos_ += 4; return true; }

        // Number
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start) return false;
        std::string tmp(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        out.type = Json::Number;
        out.num = std::strtod(tmp.c_str(), &endp);
        return endp != tmp.c_str();
    }

    std::string_view s_;
    size_t pos_ = 0;
};

// ============================================================================
// Qwen4 XML <tool_call> parser:
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
// Converts to OpenAI {name, arguments_json}.
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

static std::string trim_newlines(std::string_view sv) {
    size_t a = 0, b = sv.size();
    if (a < b && sv[a] == '\n') ++a;
    if (b > a && sv[b - 1] == '\n') --b;
    return std::string(sv.substr(a, b - a));
}

static bool parse_qwen4_tool_call_xml(std::string_view xml, int call_idx, ParsedToolCall& out) {
    size_t fn_pos = xml.find("<function=");
    if (fn_pos == std::string_view::npos) {
        // Fallback: try raw JSON {"name": ..., "arguments": ...}
        Json j;
        JsonParser p(xml);
        if (p.parse(j) && j.is_object() && j.get("name")) {
            out.id = "call_q4m_" + std::to_string(call_idx);
            out.name = j.str_or("name");
            const Json* args = j.get("arguments");
            out.arguments_json = args ? (args->is_string() ? args->str : json_dump(*args)) : "{}";
            return true;
        }
        return false;
    }
    size_t fn_end = xml.find('>', fn_pos + 10);
    if (fn_end == std::string_view::npos) return false;
    out.name = std::string(xml.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
    out.id = "call_q4m_" + std::to_string(call_idx);

    std::string args = "{";
    bool first = true;
    size_t pos = fn_end + 1;
    while (true) {
        size_t p_start = xml.find("<parameter=", pos);
        if (p_start == std::string_view::npos) break;
        size_t p_name_end = xml.find('>', p_start + 11);
        if (p_name_end == std::string_view::npos) break;
        std::string pname(xml.substr(p_start + 11, p_name_end - (p_start + 11)));
        size_t p_close = xml.find("</parameter>", p_name_end + 1);
        if (p_close == std::string_view::npos) break;
        std::string pval = trim_newlines(xml.substr(p_name_end + 1, p_close - (p_name_end + 1)));

        if (!first) args.push_back(',');
        first = false;
        args += json_escape(pname);
        args.push_back(':');

        // Keep valid JSON primitives/objects/arrays unquoted; quote strings cleanly
        Json probe;
        JsonParser jp(pval);
        if (!pval.empty() &&
            (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null") &&
            jp.parse(probe)) {
            args += pval;
        } else {
            args += json_escape(pval);
        }
        pos = p_close + 12;
    }
    args.push_back('}');
    out.arguments_json = std::move(args);
    return true;
}

// ============================================================================
// POSIX Socket HTTP Helpers
// ============================================================================
bool send_all(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        ssize_t w = ::send(fd, p, len, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w;
        len -= static_cast<size_t>(w);
    }
    return true;
}

bool send_str(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd) {
    static const char* kHeaders =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    return send_str(fd, kHeaders);
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) return false;
        raw.append(buf, static_cast<size_t>(r));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > (1U << 20) && hdr_end == std::string::npos) return false;
    }

    std::string headers = raw.substr(0, hdr_end);
    size_t line_end = headers.find("\r\n");
    std::string req_line = headers.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> method >> path;
    }
    // Strip query string from path
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    size_t content_len = 0;
    bool chunked = false;
    std::istringstream hiss(headers.substr(line_end + 2));
    std::string hline;
    while (std::getline(hiss, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        size_t colon = hline.find(':');
        if (colon == std::string::npos) continue;
        std::string k = hline.substr(0, colon);
        for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        std::string v = hline.substr(colon + 1);
        while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding" && v.find("chunked") != std::string::npos) {
            chunked = true;
        }
    }

    body = raw.substr(hdr_end + 4);
    if (content_len > (64ULL << 20)) return false;

    if (!chunked) {
        while (body.size() < content_len) {
            ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
            if (r <= 0) break;
            body.append(buf, static_cast<size_t>(r));
        }
        if (body.size() > content_len) body.resize(content_len);
    } else {
        // Basic chunked decoder
        std::string decoded;
        std::string rem = std::move(body);
        for (;;) {
            size_t crlf = rem.find("\r\n");
            while (crlf == std::string::npos) {
                ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
                if (r <= 0) return false;
                rem.append(buf, static_cast<size_t>(r));
                crlf = rem.find("\r\n");
            }
            size_t csz = static_cast<size_t>(std::strtoull(rem.substr(0, crlf).c_str(), nullptr, 16));
            rem.erase(0, crlf + 2);
            if (csz == 0) break;
            while (rem.size() < csz + 2) {
                ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
                if (r <= 0) return false;
                rem.append(buf, static_cast<size_t>(r));
            }
            decoded.append(rem, 0, csz);
            rem.erase(0, csz + 2);
        }
        body = std::move(decoded);
    }
    return true;
}

std::string extract_content_text(const Json* c) {
    if (!c || c->is_null()) return "";
    if (c->is_string()) return c->str;
    if (c->is_array()) {
        std::string out;
        for (const auto& part : c->arr) {
            if (part.is_string()) out += part.str;
            else if (part.is_object() && part.str_or("type") == "text") out += part.str_or("text");
        }
        return out;
    }
    return json_dump(*c);
}

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

OpenAIServer::OpenAIServer(Qwen4ExpModel& model, const Tokenizer& tokenizer, const ServerConfig& cfg)
    : model_(model), tok_(tokenizer), cfg_(cfg) {}

OpenAIServer::~OpenAIServer() {
    stop();
}

void OpenAIServer::stop() {
    stop_flag_.store(true);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

bool OpenAIServer::run(std::string* err_out) {
    std::signal(SIGPIPE, SIG_IGN);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err_out) *err_out = "socket() failed";
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) <= 0) {
        if (err_out) *err_out = "Invalid bind host: " + cfg_.host;
        stop();
        return false;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err_out) *err_out = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port);
        stop();
        return false;
    }

    if (::listen(listen_fd_, 16) != 0) {
        if (err_out) *err_out = "listen() failed";
        stop();
        return false;
    }

    std::printf("[q4metal] OpenAI/OpenCode server listening on http://%s:%d (alias=%s, mtp_max=%d, reasoning_budget=%d)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.model_alias.c_str(),
                cfg_.mtp_draft_max, cfg_.reasoning_budget);
    std::fflush(stdout);

    while (!stop_flag_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (stop_flag_.load()) break;
            continue;
        }
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        handle_client(cfd);
        ::close(cfd);
    }

    return true;
}

void OpenAIServer::handle_client(int client_fd) {
    std::string method, path, body;
    if (!read_http_request(client_fd, method, path, body)) return;

    if (method == "OPTIONS") {
        send_http_json(client_fd, 200, "OK", "{}");
        return;
    }
    if (method == "GET" && path == "/health") {
        send_http_json(client_fd, 200, "OK",
                       "{\"status\":\"ok\",\"model\":" + json_escape(cfg_.model_alias) + "}");
        return;
    }
    if (method == "GET" && (path == "/v1/models" || path == "/models")) {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(cfg_.model_alias)
            << ",\"object\":\"model\",\"created\":" << unix_now()
            << ",\"owned_by\":\"q4metal\",\"meta\":{\"n_ctx_train\":" << model_.kv_cache().max_ctx() << "}}]}";
        send_http_json(client_fd, 200, "OK", oss.str());
        return;
    }
    if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
        handle_chat_completions(client_fd, body);
        return;
    }
    if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
        handle_completions(client_fd, body);
        return;
    }

    send_http_json(client_fd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
}

void OpenAIServer::handle_chat_completions(int client_fd, const std::string& body) {
    Json req;
    JsonParser parser(body);
    if (!parser.parse(req) || !req.is_object()) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    // 1. Parse messages
    std::vector<ChatMessage> messages;
    if (const Json* msgs = req.get("messages"); msgs && msgs->is_array()) {
        for (const auto& m : msgs->arr) {
            if (!m.is_object()) continue;
            ChatMessage cm;
            cm.role = m.str_or("role", "user");
            cm.content = extract_content_text(m.get("content"));
            cm.reasoning_content = m.str_or("reasoning_content");
            cm.tool_call_id = m.str_or("tool_call_id");
            if (const Json* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->arr) {
                    ChatToolCall ctc;
                    ctc.id = tc.str_or("id");
                    if (const Json* fn = tc.get("function"); fn && fn->is_object()) {
                        ctc.name = fn->str_or("name");
                        const Json* args = fn->get("arguments");
                        Json args_obj;
                        if (args && args->is_string()) {
                            ctc.raw_arguments_json = args->str;
                            JsonParser ap(args->str);
                            ap.parse(args_obj);
                        } else if (args && args->is_object()) {
                            args_obj = *args;
                        }
                        if (args_obj.is_object()) {
                            for (const auto& [k, v] : args_obj.obj) {
                                ctc.params.emplace_back(k, v.is_string() ? v.str : json_dump(v));
                            }
                        }
                    }
                    cm.tool_calls.push_back(std::move(ctc));
                }
            }
            messages.push_back(std::move(cm));
        }
    }

    // 2. Parse tools & formatting options
    ChatFormatOptions fopts;
    fopts.add_generation_prompt = true;
    fopts.preserve_reasoning = cfg_.preserve_reasoning;
    fopts.enable_thinking = req.bool_or("enable_thinking", true);
    if (const Json* tools = req.get("tools"); tools && tools->is_array()) {
        for (const auto& t : tools->arr) {
            fopts.tools_json.push_back(json_dump(t));
        }
    }

    const std::string prompt_str = tok_.render_chat_prompt(messages, fopts);
    const std::vector<int32_t> full_prompt_ids = tok_.encode(prompt_str, true);

    // 3. Sampling & generation config
    GenerateConfig gcfg;
    int32_t max_toks = static_cast<int32_t>(req.num_or("max_completion_tokens",
                                            req.num_or("max_tokens", cfg_.default_max_tokens)));
    gcfg.max_tokens = std::max(1, max_toks);
    gcfg.mtp_draft_max = cfg_.mtp_draft_max;
    gcfg.adaptive_mtp = cfg_.adaptive_mtp;
    gcfg.stop_tokens = {tok_.eos_id(), tok_.im_end_id()};

    gcfg.sampling.temperature = static_cast<float>(req.num_or("temperature", model_.config().default_temp));
    gcfg.sampling.top_k = static_cast<int32_t>(req.num_or("top_k", model_.config().default_top_k));
    gcfg.sampling.top_p = static_cast<float>(req.num_or("top_p", model_.config().default_top_p));
    gcfg.sampling.min_p = static_cast<float>(req.num_or("min_p", 0.0));
    gcfg.sampling.repeat_penalty = static_cast<float>(req.num_or("repeat_penalty", 1.0));
    gcfg.sampling.reasoning_budget = static_cast<int32_t>(req.num_or("reasoning_budget", cfg_.reasoning_budget));
    gcfg.sampling.think_start_id = tok_.think_start_id();
    gcfg.sampling.think_end_id = tok_.think_end_id();
    if (const Json* sd = req.get("seed"); sd && sd->is_number()) {
        gcfg.sampling.seed = static_cast<uint64_t>(sd->num);
    } else {
        gcfg.sampling.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    const bool stream = req.bool_or("stream", false);
    const std::string req_id = "chatcmpl-q4m-" + std::to_string(unix_now());
    const int64_t created = unix_now();

    // 4. Multi-turn prefix reuse: try longest matching checkpoint first (turn-end slot 0,
    //    then prompt-end slot 1 for --no-reasoning-preserve when <think> was stripped).
    std::vector<int32_t> delta_prompt_ids;
    bool reused_prefix = false;
    auto try_restore = [&](int32_t slot, const std::vector<int32_t>& toks, int32_t m2, int32_t m1) -> bool {
        const int32_t ckpt_pos = model_.kv_cache().checkpoint_pos(slot);
        if (ckpt_pos > 0 &&
            toks.size() == static_cast<size_t>(ckpt_pos) &&
            full_prompt_ids.size() > static_cast<size_t>(ckpt_pos) &&
            std::equal(toks.begin(), toks.end(), full_prompt_ids.begin())) {
            if (model_.kv_cache().restore_checkpoint(ckpt_pos, slot)) {
                model_.set_ple_history(m2, m1);
                gcfg.prev_mtp_h = model_.kv_cache().checkpoint_last_h(slot);
                delta_prompt_ids.assign(full_prompt_ids.begin() + ckpt_pos, full_prompt_ids.end());
                return true;
            }
        }
        return false;
    };
    if (try_restore(0, cached_prefix_tokens_, cached_m2_, cached_m1_) ||
        try_restore(1, cached_prompt_tokens_, cached_prompt_m2_, cached_prompt_m1_)) {
        reused_prefix = true;
    } else {
        model_.reset_state();
        delta_prompt_ids = full_prompt_ids;
    }

    // 5. Streaming state machine for <think> (reasoning_content), <tool_call> (tool_calls), and normal content
    enum class ParseMode { Normal, Thinking, ToolCall };
    ParseMode mode = ParseMode::Normal;
    std::string acc_content;
    std::string acc_reasoning;
    std::string tool_xml_buf;
    std::vector<ParsedToolCall> parsed_tools;
    bool client_alive = true;

    if (stream) {
        client_alive = send_sse_headers(client_fd);
        // Emit initial role delta per OpenAI SSE convention
        if (client_alive) {
            std::ostringstream oss;
            oss << "data: {\"id\":" << json_escape(req_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
                << ",\"model\":" << json_escape(cfg_.model_alias)
                << ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            client_alive = send_str(client_fd, oss.str());
        }
    }

    auto emit_sse_delta = [&](const char* field, const std::string& text) {
        if (!stream || !client_alive || text.empty()) return;
        std::ostringstream oss;
        oss << "data: {\"id\":" << json_escape(req_id)
            << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
            << ",\"model\":" << json_escape(cfg_.model_alias)
            << ",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":" << json_escape(text)
            << "},\"finish_reason\":null}]}\n\n";
        client_alive = send_str(client_fd, oss.str());
    };

    auto emit_sse_tool_call = [&](int idx, const ParsedToolCall& ptc) {
        if (!stream || !client_alive) return;
        std::ostringstream oss;
        oss << "data: {\"id\":" << json_escape(req_id)
            << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
            << ",\"model\":" << json_escape(cfg_.model_alias)
            << ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
            << ",\"id\":" << json_escape(ptc.id)
            << ",\"type\":\"function\",\"function\":{\"name\":" << json_escape(ptc.name)
            << ",\"arguments\":" << json_escape(ptc.arguments_json) << "}}]},\"finish_reason\":null}]}\n\n";
        client_alive = send_str(client_fd, oss.str());
    };

    SpeculativeDecoder decoder(model_);
    std::vector<int32_t> gen_ids;
    GenerateStats stats{};
    std::string err;

    auto on_token = [&](int32_t tid) -> bool {
        if (!client_alive) return false;
        if (tid == tok_.eos_id() || tid == tok_.im_end_id()) return false;

        if (tid == tok_.think_start_id()) {
            mode = ParseMode::Thinking;
            return true;
        }
        if (tid == tok_.think_end_id()) {
            mode = ParseMode::Normal;
            return true;
        }
        if (tid == tok_.tool_call_start_id()) {
            mode = ParseMode::ToolCall;
            tool_xml_buf.clear();
            return true;
        }
        if (tid == tok_.tool_call_end_id()) {
            mode = ParseMode::Normal;
            ParsedToolCall ptc;
            if (parse_qwen4_tool_call_xml(tool_xml_buf, static_cast<int>(parsed_tools.size()), ptc)) {
                int idx = static_cast<int>(parsed_tools.size());
                parsed_tools.push_back(ptc);
                emit_sse_tool_call(idx, ptc);
            }
            tool_xml_buf.clear();
            return true;
        }

        std::string piece = tok_.decode_token(tid, true);
        if (piece.empty()) return true;

        if (mode == ParseMode::Thinking) {
            acc_reasoning += piece;
            emit_sse_delta("reasoning_content", piece);
        } else if (mode == ParseMode::ToolCall) {
            tool_xml_buf += piece;
        } else {
            acc_content += piece;
            emit_sse_delta("content", piece);
        }
        return client_alive;
    };

    PrefillCallback on_prefill_done;
    if (!cfg_.preserve_reasoning) {
        on_prefill_done = [&](int32_t seq_len, const float* h_last, int32_t m2, int32_t m1) {
            if (seq_len > 0 && static_cast<size_t>(seq_len) == full_prompt_ids.size() &&
                seq_len < model_.kv_cache().max_ctx() - 256) {
                if (model_.kv_cache().save_checkpoint(seq_len, h_last, /*ckpt_idx=*/1)) {
                    cached_prompt_tokens_ = full_prompt_ids;
                    cached_prompt_m2_ = m2;
                    cached_prompt_m1_ = m1;
                }
            }
        };
    }

    if (!decoder.generate(delta_prompt_ids, gcfg, gen_ids, stats, on_token, &err, on_prefill_done)) {
        if (!stream) {
            send_http_json(client_fd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":" + json_escape(err) + "}}");
        }
        return;
    }

    // Save turn-boundary checkpoint after generation so the next OpenCode turn reuses the full prefix!
    {
        int32_t new_pos = model_.kv_cache().seq_len();
        if (new_pos > 0 && new_pos < model_.kv_cache().max_ctx() - 256) {
            cached_prefix_tokens_ = full_prompt_ids;
            // Only include tokens actually consumed into kv_cache (gen_ids up to seq_len)
            size_t total_consumed = static_cast<size_t>(new_pos);
            for (int32_t g : gen_ids) {
                if (cached_prefix_tokens_.size() < total_consumed) cached_prefix_tokens_.push_back(g);
            }
            if (cached_prefix_tokens_.size() == total_consumed &&
                model_.kv_cache().save_checkpoint(new_pos, model_.last_trunk_h(), /*ckpt_idx=*/0)) {
                cached_m2_ = model_.prev_m2();
                cached_m1_ = model_.prev_m1();
            } else {
                cached_prefix_tokens_.clear();
            }
        }
    }

    const char* finish_reason = !parsed_tools.empty()
                                    ? "tool_calls"
                                    : (stats.generated_tokens >= gcfg.max_tokens ? "length" : "stop");

    std::printf("[REQ ] prompt=%zu (%s%d) %.1f tok/s | gen=%d %.2f tok/s | mtp=%.1f%% (%d/%d) | finish=%s\n",
                full_prompt_ids.size(), reused_prefix ? "cached+" : "", stats.prompt_tokens,
                stats.prefill_tok_s(), stats.generated_tokens, stats.decode_tok_s(),
                stats.mtp_accept_rate(), stats.mtp_accepted, stats.mtp_drafted, finish_reason);
    std::fflush(stdout);

    if (stream) {
        if (client_alive) {
            std::ostringstream oss;
            oss << "data: {\"id\":" << json_escape(req_id)
                << ",\"object\":\"chat.completion.chunk\",\"created\":" << created
                << ",\"model\":" << json_escape(cfg_.model_alias)
                << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":" << json_escape(finish_reason) << "}]"
                << ",\"usage\":{\"prompt_tokens\":" << full_prompt_ids.size()
                << ",\"completion_tokens\":" << stats.generated_tokens
                << ",\"total_tokens\":" << (full_prompt_ids.size() + static_cast<size_t>(stats.generated_tokens))
                << "}}\n\n"
                << "data: [DONE]\n\n";
            send_str(client_fd, oss.str());
        }
        return;
    }

    // Non-streaming JSON response
    std::ostringstream oss;
    oss << "{\"id\":" << json_escape(req_id)
        << ",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":" << json_escape(cfg_.model_alias)
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
        << (acc_content.empty() && !parsed_tools.empty() ? "null" : json_escape(acc_content));
    if (!acc_reasoning.empty()) {
        oss << ",\"reasoning_content\":" << json_escape(acc_reasoning);
    }
    if (!parsed_tools.empty()) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0; i < parsed_tools.size(); ++i) {
            if (i > 0) oss << ",";
            oss << "{\"id\":" << json_escape(parsed_tools[i].id)
                << ",\"type\":\"function\",\"function\":{\"name\":" << json_escape(parsed_tools[i].name)
                << ",\"arguments\":" << json_escape(parsed_tools[i].arguments_json) << "}}";
        }
        oss << "]";
    }
    oss << "},\"finish_reason\":" << json_escape(finish_reason) << "}]"
        << ",\"usage\":{\"prompt_tokens\":" << full_prompt_ids.size()
        << ",\"completion_tokens\":" << stats.generated_tokens
        << ",\"total_tokens\":" << (full_prompt_ids.size() + static_cast<size_t>(stats.generated_tokens)) << "}"
        << ",\"timings\":{\"prompt_per_second\":" << stats.prefill_tok_s()
        << ",\"predicted_per_second\":" << stats.decode_tok_s()
        << ",\"mtp_acceptance_rate\":" << stats.mtp_accept_rate() << "}}";

    send_http_json(client_fd, 200, "OK", oss.str());
}

void OpenAIServer::handle_completions(int client_fd, const std::string& body) {
    Json req;
    JsonParser parser(body);
    if (!parser.parse(req) || !req.is_object()) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    std::string prompt = req.str_or("prompt");
    auto prompt_ids = tok_.encode(prompt, true);
    if (prompt_ids.empty()) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Empty prompt\"}}");
        return;
    }

    // /v1/completions overwrites the shared QSA K/V buffers, so invalidate chat checkpoints.
    model_.kv_cache().invalidate_checkpoints();
    cached_prefix_tokens_.clear();
    cached_prompt_tokens_.clear();
    model_.reset_state();
    GenerateConfig gcfg;
    gcfg.max_tokens = std::max(1, static_cast<int32_t>(req.num_or("max_tokens", 128)));
    gcfg.mtp_draft_max = cfg_.mtp_draft_max;
    gcfg.adaptive_mtp = cfg_.adaptive_mtp;
    gcfg.stop_tokens = {tok_.eos_id(), tok_.im_end_id()};
    gcfg.sampling.temperature = static_cast<float>(req.num_or("temperature", 0.0));
    gcfg.sampling.top_k = static_cast<int32_t>(req.num_or("top_k", 20));
    gcfg.sampling.top_p = static_cast<float>(req.num_or("top_p", 0.95));

    SpeculativeDecoder decoder(model_);
    std::vector<int32_t> gen_ids;
    GenerateStats stats{};
    std::string err;
    if (!decoder.generate(prompt_ids, gcfg, gen_ids, stats, nullptr, &err)) {
        send_http_json(client_fd, 500, "Internal Server Error",
                       "{\"error\":{\"message\":" + json_escape(err) + "}}");
        return;
    }

    std::string text = tok_.decode(gen_ids, true);
    std::ostringstream oss;
    oss << "{\"id\":\"cmpl-q4m\",\"object\":\"text_completion\",\"created\":" << unix_now()
        << ",\"model\":" << json_escape(cfg_.model_alias)
        << ",\"choices\":[{\"text\":" << json_escape(text)
        << ",\"index\":0,\"finish_reason\":\"stop\"}]"
        << ",\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
        << ",\"completion_tokens\":" << stats.generated_tokens
        << ",\"total_tokens\":" << (prompt_ids.size() + static_cast<size_t>(stats.generated_tokens)) << "}"
        << ",\"timings\":{\"prompt_per_second\":" << stats.prefill_tok_s()
        << ",\"predicted_per_second\":" << stats.decode_tok_s() << "}}";
    send_http_json(client_fd, 200, "OK", oss.str());
}

}  // namespace q4metal
