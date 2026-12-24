#include "q4metal/gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <regex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4metal {

size_t ggml_block_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:
            return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
            return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ1_S:
        case GgmlType::IQ3_S:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ1_M:
            return 256;
    }
    return 1;
}

size_t ggml_type_size(GgmlType type) {
    switch (type) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q4_1:    return 20;
        case GgmlType::Q5_0:    return 22;
        case GgmlType::Q5_1:    return 24;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q8_1:    return 36;
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::IQ1_M:   return 56;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
    }
    return 0;
}

const char* ggml_type_name(GgmlType type) {
    switch (type) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::BF16:    return "BF16";
        case GgmlType::Q4_0:    return "Q4_0";
        case GgmlType::Q4_1:    return "Q4_1";
        case GgmlType::Q5_0:    return "Q5_0";
        case GgmlType::Q5_1:    return "Q5_1";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q8_1:    return "Q8_1";
        case GgmlType::Q2_K:    return "Q2_K";
        case GgmlType::Q3_K:    return "Q3_K";
        case GgmlType::Q4_K:    return "Q4_K";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::Q8_K:    return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S:   return "IQ1_S";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ3_S:   return "IQ3_S";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::IQ4_XS:  return "IQ4_XS";
        case GgmlType::IQ1_M:   return "IQ1_M";
        case GgmlType::I8:      return "I8";
        case GgmlType::I16:     return "I16";
        case GgmlType::I32:     return "I32";
        case GgmlType::I64:     return "I64";
        case GgmlType::F64:     return "F64";
    }
    return "UNKNOWN";
}

size_t ggml_row_bytes(GgmlType type, uint64_t ne0) {
    size_t blk = ggml_block_size(type);
    size_t tsz = ggml_type_size(type);
    return static_cast<size_t>((ne0 / blk) * tsz);
}

int64_t GgufValue::as_i64(int64_t def) const {
    switch (type) {
        case 0:  return std::get<uint8_t>(scalar);
        case 1:  return std::get<int8_t>(scalar);
        case 2:  return std::get<uint16_t>(scalar);
        case 3:  return std::get<int16_t>(scalar);
        case 4:  return std::get<uint32_t>(scalar);
        case 5:  return std::get<int32_t>(scalar);
        case 10: return static_cast<int64_t>(std::get<uint64_t>(scalar));
        case 11: return std::get<int64_t>(scalar);
        default: return def;
    }
}

double GgufValue::as_f64(double def) const {
    switch (type) {
        case 6:  return std::get<float>(scalar);
        case 12: return std::get<double>(scalar);
        default: return static_cast<double>(as_i64(static_cast<int64_t>(def)));
    }
}

bool GgufValue::as_bool(bool def) const {
    if (type == 7) return std::get<bool>(scalar);
    return def;
}

const std::string& GgufValue::as_string() const {
    static const std::string kEmpty;
    if (type == 8) return std::get<std::string>(scalar);
    return kEmpty;
}

namespace {

class FileReader {
public:
    explicit FileReader(int fd) : fd_(fd) {}

    bool read_exact(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (buf_pos_ < buf_end_) {
                size_t avail = buf_end_ - buf_pos_;
                size_t take = std::min(avail, rem);
                std::memcpy(p, buf_ + buf_pos_, take);
                buf_pos_ += take;
                p += take;
                rem -= take;
                file_pos_ += take;
            } else {
                ssize_t r = ::pread(fd_, buf_, sizeof(buf_), static_cast<off_t>(raw_off_));
                if (r <= 0) return false;
                raw_off_ += static_cast<uint64_t>(r);
                buf_pos_ = 0;
                buf_end_ = static_cast<size_t>(r);
            }
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& out) {
        return read_exact(&out, sizeof(T));
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read_pod(len)) return false;
        if (len > (256ULL << 20)) return false;  // sanity guard
        out.resize(static_cast<size_t>(len));
        if (len > 0 && !read_exact(out.data(), static_cast<size_t>(len))) return false;
        return true;
    }

    bool skip(uint64_t n) {
        if (buf_pos_ + n <= buf_end_) {
            buf_pos_ += static_cast<size_t>(n);
            file_pos_ += n;
            return true;
        }
        file_pos_ += n;
        raw_off_ = file_pos_;
        buf_pos_ = 0;
        buf_end_ = 0;
        return true;
    }

    uint64_t tell() const { return file_pos_; }

private:
    int fd_;
    uint8_t buf_[1 << 16];
    size_t buf_pos_ = 0;
    size_t buf_end_ = 0;
    uint64_t raw_off_ = 0;
    uint64_t file_pos_ = 0;
};

bool read_gguf_value(FileReader& r, uint32_t vtype, GgufValue& val, bool keep) {
    val.type = vtype;
    switch (vtype) {
        case 0: { uint8_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 1: { int8_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 2: { uint16_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 3: { int16_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 4: { uint32_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 5: { int32_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 6: { float x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 7: { uint8_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = (x != 0); return true; }
        case 8: {
            if (!keep) {
                uint64_t len = 0;
                return r.read_pod(len) && r.skip(len);
            }
            std::string s;
            if (!r.read_string(s)) return false;
            val.scalar = std::move(s);
            return true;
        }
        case 10: { uint64_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 11: { int64_t x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 12: { double x; if (!r.read_pod(x)) return false; if (keep) val.scalar = x; return true; }
        case 9: {
            uint32_t et = 0;
            uint64_t count = 0;
            if (!r.read_pod(et) || !r.read_pod(count)) return false;
            val.elem_type = et;
            auto read_vec = [&](auto& vec) -> bool {
                using Elem = typename std::decay_t<decltype(vec)>::value_type;
                if (!keep) return r.skip(count * sizeof(Elem));
                vec.resize(static_cast<size_t>(count));
                return count == 0 || r.read_exact(vec.data(), static_cast<size_t>(count) * sizeof(Elem));
            };
            switch (et) {
                case 0: return read_vec(val.arr_u8);
                case 1: return read_vec(val.arr_i8);
                case 2: return read_vec(val.arr_u16);
                case 3: return read_vec(val.arr_i16);
                case 4: return read_vec(val.arr_u32);
                case 5: return read_vec(val.arr_i32);
                case 6: return read_vec(val.arr_f32);
                case 7: {
                    if (!keep) return r.skip(count);
                    std::vector<uint8_t> tmp(static_cast<size_t>(count));
                    if (count > 0 && !r.read_exact(tmp.data(), tmp.size())) return false;
                    val.arr_bool.resize(tmp.size());
                    for (size_t i = 0; i < tmp.size(); ++i) val.arr_bool[i] = (tmp[i] != 0);
                    return true;
                }
                case 8: {
                    if (keep) val.arr_str.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) {
                        if (!keep) {
                            uint64_t len = 0;
                            if (!r.read_pod(len) || !r.skip(len)) return false;
                        } else {
                            std::string s;
                            if (!r.read_string(s)) return false;
                            val.arr_str.push_back(std::move(s));
                        }
                    }
                    return true;
                }
                case 10: return read_vec(val.arr_u64);
                case 11: return read_vec(val.arr_i64);
                case 12: return read_vec(val.arr_f64);
                default: return false;
            }
        }
        default:
            return false;
    }
}

std::string make_shard_path(const std::string& first_path, int shard_no_1based, int split_count) {
    // Replace -00001-of-00002.gguf pattern
    std::regex pat(R"(-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_search(first_path, m, pat)) return {};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", shard_no_1based, split_count);
    return first_path.substr(0, static_cast<size_t>(m.position())) + buf;
}

bool is_direct_io_tensor(const std::string& name) {
    return name == "per_layer_token_embd.weight";
}

}  // namespace

GgufModel::~GgufModel() {
    close();
}

GgufModel::GgufModel(GgufModel&& other) noexcept
    : shards_(std::move(other.shards_)),
      kv_(std::move(other.kv_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)) {
    other.shards_.clear();
}

GgufModel& GgufModel::operator=(GgufModel&& other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        kv_ = std::move(other.kv_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        other.shards_.clear();
    }
    return *this;
}

void GgufModel::close() {
    for (auto& s : shards_) {
        if (s.mapped_ptr != nullptr && s.mapped_ptr != MAP_FAILED) {
            ::munmap(s.mapped_ptr, s.mapped_size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
    shards_.clear();
    kv_.clear();
    tensors_.clear();
    tensor_index_.clear();
}

bool GgufModel::load(const std::string& first_shard_path, std::string* err_out) {
    close();
    if (!load_single_shard(first_shard_path, 0, true, err_out)) {
        close();
        return false;
    }

    int split_count = 1;
    if (const auto* sc = find_kv("split.count")) {
        split_count = static_cast<int>(sc->as_i64(1));
    }

    for (int i = 1; i < split_count; ++i) {
        std::string spath = make_shard_path(first_shard_path, i + 1, split_count);
        if (spath.empty()) {
            if (err_out) *err_out = "Could not derive split shard path from: " + first_shard_path;
            close();
            return false;
        }
        if (!load_single_shard(spath, static_cast<uint32_t>(i), false, err_out)) {
            close();
            return false;
        }
    }

    return true;
}

bool GgufModel::load_single_shard(const std::string& path, uint32_t shard_idx, bool load_kv, std::string* err_out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = "Failed to open GGUF file: " + path;
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        if (err_out) *err_out = "Failed to fstat GGUF file: " + path;
        return false;
    }

    GgufShard shard;
    shard.path = path;
    shard.fd = fd;
    shard.file_size = static_cast<uint64_t>(st.st_size);

    FileReader r(fd);
    char magic[4]{};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_exact(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read_pod(version) || !r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
        ::close(fd);
        if (err_out) *err_out = "Invalid GGUF header in: " + path;
        return false;
    }
    if (version < 2 || version > 3) {
        ::close(fd);
        if (err_out) *err_out = "Unsupported GGUF version: " + std::to_string(version);
        return false;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key) || !r.read_pod(vtype)) {
            ::close(fd);
            if (err_out) *err_out = "Failed reading GGUF KV entry in: " + path;
            return false;
        }
        bool keep = load_kv || (key == "general.alignment");
        GgufValue val;
        if (!read_gguf_value(r, vtype, val, keep)) {
            ::close(fd);
            if (err_out) *err_out = "Failed reading GGUF value for key: " + key;
            return false;
        }
        if (key == "general.alignment") {
            alignment = static_cast<uint32_t>(val.as_i64(32));
        }
        if (load_kv) {
            kv_[std::move(key)] = std::move(val);
        }
    }

    std::vector<TensorInfo> shard_tensors;
    shard_tensors.reserve(static_cast<size_t>(n_tensors));
    bool all_direct_io = (n_tensors > 0);

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        if (!r.read_string(ti.name) || !r.read_pod(ti.n_dims)) {
            ::close(fd);
            if (err_out) *err_out = "Failed reading tensor header in: " + path;
            return false;
        }
        if (ti.n_dims > 4) {
            ::close(fd);
            if (err_out) *err_out = "Tensor has >4 dims: " + ti.name;
            return false;
        }
        ti.dims = {1, 1, 1, 1};
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!r.read_pod(ti.dims[d])) {
                ::close(fd);
                if (err_out) *err_out = "Failed reading tensor dims: " + ti.name;
                return false;
            }
        }
        uint32_t ttype = 0;
        if (!r.read_pod(ttype) || !r.read_pod(ti.data_offset)) {
            ::close(fd);
            if (err_out) *err_out = "Failed reading tensor type/offset: " + ti.name;
            return false;
        }
        ti.type = static_cast<GgmlType>(ttype);
        ti.shard_idx = shard_idx;
        uint64_t n_rows = ti.dims[1] * ti.dims[2] * ti.dims[3];
        ti.nbytes = static_cast<uint64_t>(ggml_row_bytes(ti.type, ti.dims[0])) * n_rows;
        if (!is_direct_io_tensor(ti.name)) {
            all_direct_io = false;
        }
        shard_tensors.push_back(std::move(ti));
    }

    uint64_t cur_off = r.tell();
    uint64_t data_start = (cur_off + alignment - 1) / alignment * alignment;
    shard.alignment = alignment;
    shard.data_start = data_start;
    shard.direct_io = all_direct_io;

    if (shard.direct_io) {
        // Strictly bypass macOS unified page cache for the 11.52 GB PLE/Engram shard!
        // Never mmap this shard so it consumes 0 bytes of RAM/page cache.
        ::fcntl(fd, F_NOCACHE, 1);
        shard.mapped_ptr = nullptr;
        shard.mapped_size = 0;
    } else {
        void* ptr = ::mmap(nullptr, static_cast<size_t>(shard.file_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd);
            if (err_out) *err_out = "mmap failed for GGUF shard: " + path;
            return false;
        }
        shard.mapped_ptr = ptr;
        shard.mapped_size = static_cast<size_t>(shard.file_size);
    }

    for (auto& ti : shard_tensors) {
        ti.file_offset = data_start + ti.data_offset;
        size_t idx = tensors_.size();
        tensor_index_[ti.name] = idx;
        tensors_.push_back(std::move(ti));
    }

    shards_.push_back(std::move(shard));
    return true;
}

const GgufValue* GgufModel::find_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

const TensorInfo* GgufModel::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const void* GgufModel::tensor_data(const TensorInfo& t) const {
    if (t.shard_idx >= shards_.size()) return nullptr;
    const auto& s = shards_[t.shard_idx];
    if (s.direct_io || s.mapped_ptr == nullptr) return nullptr;
    if (t.file_offset + t.nbytes > s.mapped_size) return nullptr;
    return static_cast<const uint8_t*>(s.mapped_ptr) + t.file_offset;
}

const void* GgufModel::tensor_data(const std::string& name) const {
    const auto* t = find_tensor(name);
    return t ? tensor_data(*t) : nullptr;
}

Qwen4ExpConfig GgufModel::parse_qwen4_config() const {
    Qwen4ExpConfig cfg;
    auto get_i32 = [&](const std::string& k, int32_t def) -> int32_t {
        const auto* v = find_kv(k);
        return v ? static_cast<int32_t>(v->as_i64(def)) : def;
    };
    auto get_f32 = [&](const std::string& k, float def) -> float {
        const auto* v = find_kv(k);
        return v ? static_cast<float>(v->as_f64(def)) : def;
    };
    auto get_str = [&](const std::string& k) -> std::string {
        const auto* v = find_kv(k);
        return v ? v->as_string() : std::string{};
    };

    cfg.architecture = get_str("general.architecture");
    cfg.model_name = get_str("general.name");
    std::string p = cfg.architecture.empty() ? "qwen4exp" : cfg.architecture;

    cfg.block_count = get_i32(p + ".block_count", 41);
    cfg.nextn_predict_layers = get_i32(p + ".nextn_predict_layers", 1);
    cfg.context_length = get_i32(p + ".context_length", 1048576);
    cfg.embedding_length = get_i32(p + ".embedding_length", 2048);
    cfg.rms_norm_eps = get_f32(p + ".attention.layer_norm_rms_epsilon", 1e-6f);

    if (const auto* toks = find_kv("tokenizer.ggml.tokens")) {
        cfg.vocab_size = static_cast<int32_t>(toks->arr_str.size());
    }

    cfg.head_count = get_i32(p + ".attention.head_count", 16);
    cfg.head_count_kv = get_i32(p + ".attention.head_count_kv", 2);
    cfg.key_length = get_i32(p + ".attention.key_length", 256);
    cfg.value_length = get_i32(p + ".attention.value_length", 256);
    cfg.full_attention_interval = get_i32(p + ".full_attention_interval", 4);
    cfg.rope_dim_count = get_i32(p + ".rope.dimension_count", 64);
    cfg.rope_freq_base = get_f32(p + ".rope.freq_base", 10000000.0f);

    if (const auto* rs = find_kv(p + ".rope.dimension_sections")) {
        for (size_t i = 0; i < 4 && i < rs->arr_i32.size(); ++i) {
            cfg.rope_dim_sections[i] = rs->arr_i32[i];
        }
    }

    cfg.indexer_head_count = get_i32(p + ".attention.indexer.head_count", 4);
    cfg.indexer_key_length = get_i32(p + ".attention.indexer.key_length", 128);
    cfg.indexer_top_k = get_i32(p + ".attention.indexer.top_k", 2048);

    if (const auto* cr = find_kv(p + ".attention.compress_ratios")) {
        cfg.compress_ratios = cr->arr_i32;
    }
    if (const auto* rl = find_kv(p + ".attention.recurrent_layers")) {
        cfg.recurrent_layers = rl->arr_bool;
    }

    cfg.ssm_conv_kernel = get_i32(p + ".ssm.conv_kernel", 4);
    cfg.ssm_state_size = get_i32(p + ".ssm.state_size", 128);
    cfg.ssm_group_count = get_i32(p + ".ssm.group_count", 16);
    cfg.ssm_time_step_rank = get_i32(p + ".ssm.time_step_rank", 32);
    cfg.ssm_inner_size = get_i32(p + ".ssm.inner_size", 4096);

    cfg.expert_count = get_i32(p + ".expert_count", 256);
    cfg.expert_used_count = get_i32(p + ".expert_used_count", 8);
    cfg.expert_ffn_length = get_i32(p + ".expert_feed_forward_length", 512);
    cfg.shared_expert_ffn_length = get_i32(p + ".expert_shared_feed_forward_length", 512);

    cfg.hc_count = get_i32(p + ".hyper_connection.count", 4);
    cfg.hc_low_rank = get_i32(p + ".hyper_connection.low_rank", 256);

    if (const auto* pl = find_kv(p + ".ple.layers")) {
        if (!pl->arr_i32.empty()) {
            cfg.ple_layers = pl->arr_i32;
        } else {
            for (auto u : pl->arr_u32) cfg.ple_layers.push_back(static_cast<int32_t>(u));
        }
    }
    cfg.ple_ngram_size = get_i32(p + ".ple.ngram_size", 3);
    cfg.ple_heads_per_ngram = get_i32(p + ".ple.heads_per_ngram", 8);
    cfg.ple_conv_kernel = get_i32(p + ".ple.conv_kernel", 4);
    cfg.ple_eos_token_id = get_i32(p + ".ple.eos_token_id", 248044);
    cfg.ple_image_token_id = get_i32(p + ".ple.image_token_id", 248056);
    cfg.ple_embd_dim = get_i32(p + ".embedding_length_per_layer_input", 128);

    auto load_i64_arr = [&](const std::string& k, std::vector<int64_t>& dst) {
        if (const auto* v = find_kv(k)) {
            if (!v->arr_i64.empty()) {
                dst = v->arr_i64;
            } else if (!v->arr_u64.empty()) {
                dst.resize(v->arr_u64.size());
                for (size_t i = 0; i < v->arr_u64.size(); ++i) dst[i] = static_cast<int64_t>(v->arr_u64[i]);
            } else if (!v->arr_i32.empty()) {
                dst.resize(v->arr_i32.size());
                for (size_t i = 0; i < v->arr_i32.size(); ++i) dst[i] = v->arr_i32[i];
            } else if (!v->arr_u32.empty()) {
                dst.resize(v->arr_u32.size());
                for (size_t i = 0; i < v->arr_u32.size(); ++i) dst[i] = v->arr_u32[i];
            }
        }
    };
    load_i64_arr(p + ".ple.layer_multipliers", cfg.ple_layer_multipliers);
    load_i64_arr(p + ".ple.head_offsets", cfg.ple_head_offsets);
    load_i64_arr(p + ".ple.head_vocab_sizes", cfg.ple_head_vocab_sizes);

    cfg.eos_token_id = get_i32("tokenizer.ggml.eos_token_id", 248046);
    cfg.bos_token_id = get_i32("tokenizer.ggml.bos_token_id", 248044);
    cfg.pad_token_id = get_i32("tokenizer.ggml.padding_token_id", 248044);
    cfg.default_top_k = get_i32("general.sampling.top_k", 20);
    cfg.default_top_p = get_f32("general.sampling.top_p", 0.95f);
    cfg.default_temp = get_f32("general.sampling.temp", 1.0f);
    cfg.chat_template = get_str("tokenizer.chat_template");

    return cfg;
}

}  // namespace q4metal
