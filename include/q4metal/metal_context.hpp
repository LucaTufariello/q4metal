#pragma once

#include "q4metal/gguf.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4metal {

// Opaque wrapper around an id<MTLBuffer> (keeps pure C++ headers free of Objective-C types).
struct MetalBuffer {
    void* handle = nullptr;      // Bridged id<MTLBuffer> (retained by owner or MetalContext)
    void* contents = nullptr;    // CPU pointer for MTLStorageModeShared buffers (nullptr for Private)
    size_t size = 0;
    bool shared = true;
};

struct TensorView {
    void* mtl_buffer = nullptr;  // id<MTLBuffer>
    size_t offset = 0;           // Byte offset within mtl_buffer
    const TensorInfo* info = nullptr;
};

struct MetalDeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set = 0;
    uint64_t max_buffer_length = 0;
    uint64_t max_threadgroup_memory = 0;
    bool has_unified_memory = false;
    uint64_t current_allocated_bytes = 0;
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    // Initializes MTLDevice + MTLCommandQueue.
    bool init(std::string* err_out = nullptr);

    // Loads precompiled .metallib (if path exists) or compiles concatenated MSL source at runtime.
    bool load_library(const std::string& metallib_path,
                      const std::string& fallback_source = {},
                      std::string* err_out = nullptr);

    // Wraps Shard 1's mmap'd tensors as zero-copy 16KB-page-aligned MTLBuffer chunks.
    // Excludes token_embd.weight (540 MB) from GPU buffers to keep GPU wired set under 21.3 GB!
    bool bind_model_weights(const GgufModel& model, std::string* err_out = nullptr);

    // Resolves any GPU-resident tensor from Shard 1 to (MTLBuffer, byte offset).
    bool get_tensor_view(const std::string& name, TensorView& out) const;

    // Allocates owned GPU buffers (freed automatically when MetalContext is destroyed,
    // or explicitly via free_buffer).
    MetalBuffer alloc_shared(size_t bytes, const char* label = nullptr);
    MetalBuffer alloc_private(size_t bytes, const char* label = nullptr);
    void free_buffer(MetalBuffer& buf);

    // Retrieves (and caches) an MTLComputePipelineState* for a Metal kernel name.
    void* get_pipeline(const std::string& fn_name, std::string* err_out = nullptr);

    MetalDeviceInfo device_info() const;
    size_t bound_weight_bytes() const;
    size_t bound_chunk_count() const;

    // Raw Objective-C handles for .mm implementation files
    void* raw_device() const;
    void* raw_queue() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4metal
