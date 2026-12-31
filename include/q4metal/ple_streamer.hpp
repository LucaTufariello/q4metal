#pragma once

#include "q4metal/config.hpp"
#include "q4metal/gguf.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace q4metal {

struct PleStats {
    uint64_t total_tokens = 0;
    uint64_t total_row_lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t nvme_reads = 0;
    uint64_t io_errors = 0;
    double total_wait_ms = 0.0;
    double total_io_ms = 0.0;
};

// Direct-NVMe async PLE/Engram streamer for Shard 2 (per_layer_token_embd.weight).
// - Uses strictly F_NOCACHE pread() (0 bytes of OS page cache bloat!).
// - Maintains an optional fixed-size 4-way set-associative hot-n-gram LRU cache in RAM.
// - Overlaps NVMe fetches for blk.1 with blk.0 GPU compute via a dedicated I/O worker pool.
class PleStreamer {
public:
    PleStreamer() = default;
    ~PleStreamer();

    PleStreamer(const PleStreamer&) = delete;
    PleStreamer& operator=(const PleStreamer&) = delete;

    // Initializes streamer from a loaded GgufModel and Qwen4ExpConfig.
    // cache_mb: size of hot-n-gram LRU cache in RAM (e.g., 64 MB; 0 disables cache).
    // num_io_threads: parallel NVMe pread workers (default 4 on M1 Pro).
    bool init(const GgufModel& model,
              const Qwen4ExpConfig& cfg,
              size_t cache_mb = 64,
              int num_io_threads = 4,
              std::string* err_out = nullptr);

    void shutdown();

    // Computes the 16 row indices (8 bigram + 8 trigram) in per_layer_token_embd.weight
    // for token tok_0 given preceding tokens tok_m1 (t-1) and tok_m2 (t-2).
    // Pass negative or eos_token_id when preceding positions don't exist.
    void compute_row_indices(int32_t tok_m2, int32_t tok_m1, int32_t tok_0,
                             uint64_t out_rows[16]) const;

    // Starts async fetch of (count * 16) Q4_0 rows (each 72 bytes -> 1152 bytes/token)
    // directly into dst_unified_buf (must hold >= count * 16 * 72 bytes).
    // Call BEFORE submitting blk.0 to the GPU; call wait_ready() before blk.1 PLE kernel.
    void prefetch_batch_async(const int32_t* tokens,
                              int32_t count,
                              int32_t prev_m2,
                              int32_t prev_m1,
                              void* dst_unified_buf);

    // Blocks until the in-flight prefetch batch has finished writing into dst_unified_buf.
    void wait_ready();

    // True if NVMe worker threads are still reading; false if 100% satisfied from LRU cache!
    bool has_pending_io() const { return in_flight_; }

    GgmlType table_type() const { return table_type_; }
    size_t row_bytes() const { return row_bytes_; }
    size_t bytes_per_token() const { return row_bytes_ * static_cast<size_t>(total_heads_); }
    PleStats stats() const;
    void reset_stats();

private:
    struct CacheEntry {
        uint64_t key = UINT64_MAX;  // row_idx in per_layer_token_embd
        uint8_t  age = 0;
        uint8_t  pad[7]{};
        uint8_t  data[72]{};        // Q4_0 row (128 elems = 72 bytes)
    };
    static_assert(sizeof(CacheEntry) == 88, "CacheEntry size");

    struct CacheSet {
        CacheEntry ways[4];
    };

    struct PendingRead {
        uint64_t row_idx;
        uint8_t* dst;
    };

    struct DupCopy {
        const uint8_t* src;
        uint8_t* dst;
    };

    void worker_loop(int worker_id);
    bool cache_lookup(uint64_t row_idx, uint8_t* dst);
    void cache_insert(uint64_t row_idx, const uint8_t* src);

    int fd_ = -1;
    uint64_t table_file_offset_ = 0;
    uint64_t total_rows_ = 0;
    GgmlType table_type_ = GgmlType::Q4_0;
    size_t row_bytes_ = 72;
    int32_t total_heads_ = 16;
    int32_t heads_per_ngram_ = 8;
    int32_t eos_token_id_ = 248044;
    int64_t multipliers_[3] = {0, 0, 0};
    int64_t head_offsets_[16]{};
    int64_t head_vocab_sizes_[16]{};

    // Fixed-size 4-way set-associative hot-n-gram cache
    std::vector<CacheSet> cache_sets_;
    size_t cache_mask_ = 0;

    // Dedicated I/O worker pool
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t job_epoch_ = 0;

    std::vector<PendingRead> pending_reads_;
    std::vector<PendingRead> unique_reads_;
    std::vector<DupCopy> dup_copies_;
    std::atomic<size_t> next_read_idx_{0};
    std::atomic<size_t> completed_reads_{0};
    size_t total_pending_ = 0;
    bool in_flight_ = false;

    // Telemetry
    uint64_t stat_tokens_ = 0;
    uint64_t stat_lookups_ = 0;
    uint64_t stat_hits_ = 0;
    uint64_t stat_reads_ = 0;
    std::atomic<uint64_t> stat_io_errors_{0};
    std::atomic<bool> logged_io_error_{false};
    std::chrono::steady_clock::time_point batch_start_{};
    double stat_wait_ms_ = 0.0;
    double stat_io_ms_ = 0.0;
};

}  // namespace q4metal
