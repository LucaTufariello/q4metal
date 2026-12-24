#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "q4metal/metal_context.hpp"

#include <algorithm>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace q4metal {

namespace {

constexpr size_t kPageSize = 16384;  // Apple Silicon arm64 16 KB page size

inline size_t align_down(size_t v, size_t a) {
    return v & ~(a - 1);
}

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

}  // namespace

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    struct WeightChunk {
        id<MTLBuffer> buf = nil;
        size_t file_start = 0;
        size_t length = 0;
    };
    std::vector<WeightChunk> weight_chunks;
    std::unordered_map<std::string, TensorView> tensor_views;
    size_t bound_weight_bytes = 0;

    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    ~Impl() {
        @autoreleasepool {
            for (auto& kv : pipelines) {
                [kv.second release];
            }
            pipelines.clear();
            for (auto& c : weight_chunks) {
                [c.buf release];
            }
            weight_chunks.clear();
            [library release];
            [queue release];
            [device release];
        }
    }
};

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {}
MetalContext::~MetalContext() = default;

bool MetalContext::init(std::string* err_out) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            if (err_out) *err_out = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            if (err_out) *err_out = "Failed to create MTLCommandQueue";
            return false;
        }
        return true;
    }
}

bool MetalContext::load_library(const std::string& metallib_path,
                                const std::string& fallback_source,
                                std::string* err_out) {
    @autoreleasepool {
        if (!impl_->device) {
            if (err_out) *err_out = "MetalContext not initialized";
            return false;
        }
        if (impl_->library) {
            [impl_->library release];
            impl_->library = nil;
        }

        NSError* error = nil;
        if (!metallib_path.empty()) {
            NSString* path = [NSString stringWithUTF8String:metallib_path.c_str()];
            if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
                NSURL* url = [NSURL fileURLWithPath:path];
                impl_->library = [impl_->device newLibraryWithURL:url error:&error];
                if (impl_->library) {
                    return true;
                }
            }
        }

        if (!fallback_source.empty()) {
            NSString* src = [NSString stringWithUTF8String:fallback_source.c_str()];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeFast;
            error = nil;
            impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&error];
            [opts release];
            if (impl_->library) {
                return true;
            }
            if (err_out && error) {
                *err_out = std::string("Metal shader compile error: ") +
                           [[error localizedDescription] UTF8String];
            }
            return false;
        }

        if (err_out) {
            *err_out = error ? std::string([[error localizedDescription] UTF8String])
                             : ("Failed to load metallib: " + metallib_path);
        }
        return false;
    }
}

bool MetalContext::bind_model_weights(const GgufModel& model, std::string* err_out) {
    @autoreleasepool {
        if (!impl_->device) {
            if (err_out) *err_out = "MetalContext not initialized";
            return false;
        }
        if (model.shards().empty() || model.shards()[0].mapped_ptr == nullptr) {
            if (err_out) *err_out = "Shard 0 is not mmap'd";
            return false;
        }

        // Clear any prior bindings
        for (auto& c : impl_->weight_chunks) [c.buf release];
        impl_->weight_chunks.clear();
        impl_->tensor_views.clear();
        impl_->bound_weight_bytes = 0;

        const auto& s0 = model.shards()[0];
        const size_t max_chunk = std::min<size_t>(
            static_cast<size_t>(impl_->device.maxBufferLength),
            4ULL << 30  // 4 GB chunks: fits well under M1 Pro maxBufferLength
        );

        // Collect all GPU-resident Shard 0 tensors, excluding token_embd.weight (540 MB CPU-only!)
        std::vector<const TensorInfo*> gpu_tensors;
        gpu_tensors.reserve(model.tensors().size());
        uint64_t excl_start = UINT64_MAX;
        uint64_t excl_end = 0;

        for (const auto& t : model.tensors()) {
            if (t.shard_idx != 0) continue;
            if (t.name == "token_embd.weight") {
                excl_start = t.file_offset;
                excl_end = t.file_offset + t.nbytes;
                continue;
            }
            gpu_tensors.push_back(&t);
        }

        std::sort(gpu_tensors.begin(), gpu_tensors.end(),
                  [](const TensorInfo* a, const TensorInfo* b) {
                      return a->file_offset < b->file_offset;
                  });

        size_t i = 0;
        const size_t n = gpu_tensors.size();
        const uint8_t* mmap_base = static_cast<const uint8_t*>(s0.mapped_ptr);
        const size_t mapped_limit = align_up(s0.mapped_size, kPageSize);

        while (i < n) {
            size_t chunk_start = align_down(static_cast<size_t>(gpu_tensors[i]->file_offset), kPageSize);
            size_t chunk_end = align_up(static_cast<size_t>(gpu_tensors[i]->file_offset + gpu_tensors[i]->nbytes), kPageSize);
            size_t j = i + 1;

            while (j < n) {
                size_t next_start = static_cast<size_t>(gpu_tensors[j]->file_offset);
                size_t next_end = align_up(next_start + static_cast<size_t>(gpu_tensors[j]->nbytes), kPageSize);

                // Do not bridge across the excluded 540 MB token_embd.weight hole!
                size_t prev_raw_end = static_cast<size_t>(gpu_tensors[j - 1]->file_offset + gpu_tensors[j - 1]->nbytes);
                bool crosses_excl = (excl_start < excl_end) &&
                                    (prev_raw_end <= excl_start) && (next_start >= excl_end);
                if (crosses_excl) break;
                if (next_end - chunk_start > max_chunk) break;

                chunk_end = std::max(chunk_end, next_end);
                ++j;
            }

            if (chunk_end > mapped_limit) chunk_end = mapped_limit;
            size_t chunk_len = chunk_end - chunk_start;
            void* ptr = const_cast<uint8_t*>(mmap_base + chunk_start);

            id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:ptr
                                                                 length:chunk_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
            if (!buf) {
                if (err_out) {
                    *err_out = "newBufferWithBytesNoCopy failed for chunk offset=" +
                               std::to_string(chunk_start) + " len=" + std::to_string(chunk_len);
                }
                return false;
            }
            buf.label = [NSString stringWithFormat:@"q4metal_weights_%zu", impl_->weight_chunks.size()];
            impl_->weight_chunks.push_back({buf, chunk_start, chunk_len});
            impl_->bound_weight_bytes += chunk_len;

            for (size_t k = i; k < j; ++k) {
                const TensorInfo* ti = gpu_tensors[k];
                impl_->tensor_views[ti->name] = TensorView{
                    (void*)buf,
                    static_cast<size_t>(ti->file_offset) - chunk_start,
                    ti,
                };
            }
            i = j;
        }

        return true;
    }
}

bool MetalContext::get_tensor_view(const std::string& name, TensorView& out) const {
    auto it = impl_->tensor_views.find(name);
    if (it == impl_->tensor_views.end()) return false;
    out = it->second;
    return true;
}

MetalBuffer MetalContext::alloc_shared(size_t bytes, const char* label) {
    @autoreleasepool {
        MetalBuffer out{};
        if (!impl_->device || bytes == 0) return out;
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes
                                                       options:MTLResourceStorageModeShared];
        if (!buf) return out;
        if (label) buf.label = [NSString stringWithUTF8String:label];
        out.handle = (void*)buf;
        out.contents = [buf contents];
        out.size = bytes;
        out.shared = true;
        return out;
    }
}

MetalBuffer MetalContext::alloc_private(size_t bytes, const char* label) {
    @autoreleasepool {
        MetalBuffer out{};
        if (!impl_->device || bytes == 0) return out;
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes
                                                       options:MTLResourceStorageModePrivate];
        if (!buf) return out;
        if (label) buf.label = [NSString stringWithUTF8String:label];
        out.handle = (void*)buf;
        out.contents = nullptr;
        out.size = bytes;
        out.shared = false;
        return out;
    }
}

void MetalContext::free_buffer(MetalBuffer& buf) {
    @autoreleasepool {
        if (buf.handle) {
            id<MTLBuffer> b = (id<MTLBuffer>)buf.handle;
            [b release];
            buf.handle = nullptr;
            buf.contents = nullptr;
            buf.size = 0;
        }
    }
}

void* MetalContext::get_pipeline(const std::string& fn_name, std::string* err_out) {
    @autoreleasepool {
        auto it = impl_->pipelines.find(fn_name);
        if (it != impl_->pipelines.end()) {
            return (void*)it->second;
        }
        if (!impl_->library) {
            if (err_out) *err_out = "Metal library not loaded";
            return nullptr;
        }
        NSString* name = [NSString stringWithUTF8String:fn_name.c_str()];
        id<MTLFunction> fn = [impl_->library newFunctionWithName:name];
        if (!fn) {
            if (err_out) *err_out = "Metal function not found: " + fn_name;
            return nullptr;
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&error];
        [fn release];
        if (!pso) {
            if (err_out) {
                *err_out = "Failed to build pipeline for " + fn_name + ": " +
                           (error ? std::string([[error localizedDescription] UTF8String]) : "unknown");
            }
            return nullptr;
        }
        impl_->pipelines[fn_name] = pso;
        return (void*)pso;
    }
}

MetalDeviceInfo MetalContext::device_info() const {
    @autoreleasepool {
        MetalDeviceInfo info{};
        if (!impl_->device) return info;
        info.name = [[impl_->device name] UTF8String];
        info.recommended_max_working_set = static_cast<uint64_t>(impl_->device.recommendedMaxWorkingSetSize);
        info.max_buffer_length = static_cast<uint64_t>(impl_->device.maxBufferLength);
        info.max_threadgroup_memory = static_cast<uint64_t>(impl_->device.maxThreadgroupMemoryLength);
        info.has_unified_memory = impl_->device.hasUnifiedMemory ? true : false;
        info.current_allocated_bytes = static_cast<uint64_t>(impl_->device.currentAllocatedSize);
        return info;
    }
}

size_t MetalContext::bound_weight_bytes() const {
    return impl_->bound_weight_bytes;
}

size_t MetalContext::bound_chunk_count() const {
    return impl_->weight_chunks.size();
}

void* MetalContext::raw_device() const {
    return (void*)impl_->device;
}

void* MetalContext::raw_queue() const {
    return (void*)impl_->queue;
}

}  // namespace q4metal
