#pragma once

#include "q4metal/config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace q4metal {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

size_t ggml_block_size(GgmlType type);
size_t ggml_type_size(GgmlType type);
const char* ggml_type_name(GgmlType type);
size_t ggml_row_bytes(GgmlType type, uint64_t ne0);

using GgufScalar = std::variant<
    uint8_t, int8_t, uint16_t, int16_t,
    uint32_t, int32_t, float, bool,
    std::string, uint64_t, int64_t, double>;

struct GgufValue {
    uint32_t type = 0;         // GGUF metadata value type
    uint32_t elem_type = 0;    // For array (type == 9)
    GgufScalar scalar;
    std::vector<uint8_t>  arr_u8;
    std::vector<int8_t>   arr_i8;
    std::vector<uint16_t> arr_u16;
    std::vector<int16_t>  arr_i16;
    std::vector<uint32_t> arr_u32;
    std::vector<int32_t>  arr_i32;
    std::vector<float>    arr_f32;
    std::vector<bool>     arr_bool;
    std::vector<std::string> arr_str;
    std::vector<uint64_t> arr_u64;
    std::vector<int64_t>  arr_i64;
    std::vector<double>   arr_f64;

    int64_t as_i64(int64_t def = 0) const;
    double as_f64(double def = 0.0) const;
    bool as_bool(bool def = false) const;
    const std::string& as_string() const;
};

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    std::array<uint64_t, 4> dims = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint32_t shard_idx = 0;
    uint64_t data_offset = 0;   // Relative to shard's aligned tensor data start
    uint64_t file_offset = 0;   // Absolute byte offset in the shard file
    uint64_t nbytes = 0;

    uint64_t nelements() const {
        return dims[0] * dims[1] * dims[2] * dims[3];
    }
};

struct GgufShard {
    std::string path;
    int fd = -1;
    uint64_t file_size = 0;
    uint64_t data_start = 0;     // Aligned offset where tensor payloads begin
    uint32_t alignment = 32;
    bool direct_io = false;      // True for Shard 2 (F_NOCACHE, NEVER mmap'd)
    void* mapped_ptr = nullptr;  // Non-null only when !direct_io
    size_t mapped_size = 0;
};

class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel();

    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;
    GgufModel(GgufModel&& other) noexcept;
    GgufModel& operator=(GgufModel&& other) noexcept;

    // Loads shard 1 (and automatically discovers remaining split shards).
    // Any shard holding only direct-streamed tables (e.g. per_layer_token_embd.weight)
    // is opened strictly with F_NOCACHE and NEVER mmap'd into RAM.
    bool load(const std::string& first_shard_path, std::string* err_out = nullptr);
    void close();

    const std::vector<GgufShard>& shards() const { return shards_; }
    const std::unordered_map<std::string, GgufValue>& metadata() const { return kv_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    const GgufValue* find_kv(const std::string& key) const;
    const TensorInfo* find_tensor(const std::string& name) const;

    // Returns pointer into mmap'd shard memory for non-direct-IO tensors, or nullptr.
    const void* tensor_data(const TensorInfo& t) const;
    const void* tensor_data(const std::string& name) const;

    // Populates Qwen4ExpConfig from parsed GGUF KV metadata.
    Qwen4ExpConfig parse_qwen4_config() const;

private:
    bool load_single_shard(const std::string& path, uint32_t shard_idx, bool load_kv, std::string* err_out);

    std::vector<GgufShard> shards_;
    std::unordered_map<std::string, GgufValue> kv_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

}  // namespace q4metal
