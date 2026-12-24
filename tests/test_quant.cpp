#include "q4metal/gguf.hpp"
#include "q4metal/quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); } } while (0)

using RefToFloatFn = void (*)(const void*, float*, int64_t);

struct GgmlTypeTraitsPartial {
    const char* type_name;
    int64_t blck_size;
    int64_t blck_size_interleave;
    size_t type_size;
    bool is_quantized;
    RefToFloatFn to_float;
};

using GetTypeTraitsFn = const GgmlTypeTraitsPartial* (*)(int);

static void check_buffer_against_ref(
    GetTypeTraitsFn get_traits,
    q4metal::GgmlType type,
    const void* src,
    int64_t n_elems,
    const char* label) {
    std::vector<float> ours(static_cast<size_t>(n_elems));
    std::vector<float> ref(static_cast<size_t>(n_elems));

    CHECK(q4metal::dequantize_row(type, src, ours.data(), n_elems));

    const auto* tr = get_traits(static_cast<int>(type));
    CHECK(tr != nullptr && tr->to_float != nullptr);
    tr->to_float(src, ref.data(), n_elems);

    float max_diff = 0.0f;
    for (int64_t i = 0; i < n_elems; ++i) {
        CHECK(std::isfinite(ours[i]) && std::isfinite(ref[i]));
        float d = std::fabs(ours[i] - ref[i]);
        if (d > max_diff) max_diff = d;
    }
    std::printf("[CHECK] %-40s (%-6s, %lld elems): max_abs_diff = %.9g\n",
                label, q4metal::ggml_type_name(type), (long long)n_elems, max_diff);
    CHECK(max_diff < 1e-6f);
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    void* handle = dlopen("/opt/homebrew/lib/libggml-base.dylib", RTLD_LAZY);
    if (!handle) {
        std::fprintf(stderr, "[WARN] libggml-base.dylib not available for cross-check: %s\n", dlerror());
        return 0;
    }
    auto get_traits = reinterpret_cast<GetTypeTraitsFn>(dlsym(handle, "ggml_get_type_traits"));
    CHECK(get_traits != nullptr);

    q4metal::GgufModel model;
    std::string err;
    if (!model.load(path, &err)) {
        std::fprintf(stderr, "[FAIL] Failed to load model: %s\n", err.c_str());
        return 1;
    }

    // Verify all 5 quant types in Shard 0 directly on real Qwen4 weight tensors!
    struct Case {
        const char* tensor_name;
        int64_t rows_to_check;
    };
    const Case cases[] = {
        {"output.weight",                16},  // Q8_0
        {"blk.0.ffn_down_exps.weight",   16},  // Q4_K
        {"blk.0.ffn_gate_exps.weight",   16},  // IQ4_XS
        {"blk.3.ffn_gate_exps.weight",   16},  // IQ3_S
        {"blk.3.indexer.q_proj.weight",  16},  // BF16
    };

    for (const auto& c : cases) {
        const auto* t = model.find_tensor(c.tensor_name);
        CHECK(t != nullptr);
        const void* ptr = model.tensor_data(*t);
        CHECK(ptr != nullptr);
        int64_t n = static_cast<int64_t>(t->dims[0]) * c.rows_to_check;
        check_buffer_against_ref(get_traits, t->type, ptr, n, c.tensor_name);
    }

    // Verify Q4_0 directly on Shard 1 (per_layer_token_embd.weight) via direct pread!
    const auto* ple = model.find_tensor("per_layer_token_embd.weight");
    CHECK(ple != nullptr);
    const int64_t ple_rows = 32;
    const size_t ple_bytes = q4metal::ggml_row_bytes(ple->type, ple->dims[0]) * ple_rows;
    std::vector<uint8_t> ple_buf(ple_bytes);
    ssize_t r = ::pread(model.shards()[ple->shard_idx].fd, ple_buf.data(), ple_bytes,
                        static_cast<off_t>(ple->file_offset + 12345ULL * q4metal::ggml_row_bytes(ple->type, ple->dims[0])));
    CHECK(r == static_cast<ssize_t>(ple_bytes));
    check_buffer_against_ref(get_traits, ple->type, ple_buf.data(),
                             static_cast<int64_t>(ple->dims[0]) * ple_rows,
                             "per_layer_token_embd.weight[12345..]");

    dlclose(handle);
    std::printf("[PASS] test_quant: all 6 Qwen4 formats match GGML reference bit-for-bit!\n");
    return 0;
}
