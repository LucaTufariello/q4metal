#include "q4metal/ple_streamer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace q4metal {

namespace {

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

size_t prev_pow2(size_t x) {
    if (x == 0) return 0;
    size_t p = 1;
    while ((p << 1) <= x) p <<= 1;
    return p;
}

}  // namespace

PleStreamer::~PleStreamer() {
    shutdown();
}

bool PleStreamer::init(const GgufModel& model,
                       const Qwen4ExpConfig& cfg,
                       size_t cache_mb,
                       int num_io_threads,
                       std::string* err_out) {
    shutdown();

    const TensorInfo* ple_t = model.find_tensor("per_layer_token_embd.weight");
    if (!ple_t) {
        if (err_out) *err_out = "per_layer_token_embd.weight not found in GGUF model";
        return false;
    }
    if (ple_t->shard_idx >= model.shards().size()) {
        if (err_out) *err_out = "Invalid shard index for per_layer_token_embd.weight";
        return false;
    }

    const auto& shard = model.shards()[ple_t->shard_idx];
    if (shard.fd < 0) {
        if (err_out) *err_out = "PLE shard file descriptor is closed";
        return false;
    }

    fd_ = shard.fd;
    table_file_offset_ = ple_t->file_offset;
    total_rows_ = ple_t->dims[1];
    if (ple_t->type != GgmlType::Q4_0 && ple_t->type != GgmlType::IQ4_NL) {
        if (err_out) *err_out = std::string("Unsupported PLE table quant type: ") + ggml_type_name(ple_t->type);
        return false;
    }
    table_type_ = ple_t->type;
    row_bytes_ = ggml_row_bytes(ple_t->type, ple_t->dims[0]);
    if (row_bytes_ != 72) {
        if (err_out) *err_out = "Expected 72-byte Q4_0/IQ4_NL PLE rows, got " + std::to_string(row_bytes_);
        return false;
    }

    total_heads_ = cfg.ple_total_heads();
    heads_per_ngram_ = cfg.ple_heads_per_ngram;
    eos_token_id_ = cfg.ple_eos_token_id;

    if (total_heads_ != 16 || cfg.ple_layer_multipliers.size() < 3 ||
        cfg.ple_head_offsets.size() < 16 || cfg.ple_head_vocab_sizes.size() < 16) {
        if (err_out) *err_out = "Unexpected PLE metadata dimensions in Qwen4ExpConfig";
        return false;
    }

    for (int i = 0; i < 3; ++i) multipliers_[i] = cfg.ple_layer_multipliers[i];
    for (int i = 0; i < 16; ++i) {
        head_offsets_[i] = cfg.ple_head_offsets[i];
        head_vocab_sizes_[i] = cfg.ple_head_vocab_sizes[i];
    }

    // Allocate fixed-size 4-way set-associative hot-n-gram cache
    if (cache_mb > 0) {
        size_t target_bytes = cache_mb * 1024ULL * 1024ULL;
        size_t n_sets = prev_pow2(target_bytes / sizeof(CacheSet));
        if (n_sets < 1024) n_sets = 1024;
        cache_sets_.assign(n_sets, CacheSet{});
        cache_mask_ = n_sets - 1;
    } else {
        cache_sets_.clear();
        cache_mask_ = 0;
    }

    stop_ = false;
    job_epoch_ = 0;
    in_flight_ = false;
    reset_stats();

    int n_threads = std::max(1, std::min(num_io_threads, 16));
    workers_.reserve(static_cast<size_t>(n_threads));
    for (int i = 0; i < n_threads; ++i) {
        workers_.emplace_back(&PleStreamer::worker_loop, this, i);
    }

    return true;
}

void PleStreamer::shutdown() {
    if (!workers_.empty()) {
        wait_ready();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++job_epoch_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }
    cache_sets_.clear();
    cache_mask_ = 0;
    fd_ = -1;
}

void PleStreamer::compute_row_indices(int32_t tok_m2, int32_t tok_m1, int32_t tok_0,
                                      uint64_t out_rows[16]) const {
    // An EOS in the predecessor window cuts everything at or before it (matching qwen4exp).
    const uint64_t t0 = static_cast<uint64_t>(tok_0 >= 0 ? tok_0 : eos_token_id_);
    const bool cut1 = (tok_m1 < 0 || tok_m1 == eos_token_id_);
    const uint64_t t1 = static_cast<uint64_t>(cut1 ? eos_token_id_ : tok_m1);
    const bool cut2 = cut1 || (tok_m2 < 0 || tok_m2 == eos_token_id_);
    const uint64_t t2 = static_cast<uint64_t>(cut2 ? eos_token_id_ : tok_m2);

    const uint64_t m0 = static_cast<uint64_t>(multipliers_[0]);
    const uint64_t m1 = static_cast<uint64_t>(multipliers_[1]);
    const uint64_t m2 = static_cast<uint64_t>(multipliers_[2]);

    const uint64_t h2 = (t0 * m0) ^ (t1 * m1);
    const uint64_t h3 = h2 ^ (t2 * m2);

    for (int h = 0; h < heads_per_ngram_; ++h) {
        const uint64_t mod = static_cast<uint64_t>(head_vocab_sizes_[h]);
        out_rows[h] = static_cast<uint64_t>(head_offsets_[h]) + (h2 % mod);
    }
    for (int h = heads_per_ngram_; h < total_heads_; ++h) {
        const uint64_t mod = static_cast<uint64_t>(head_vocab_sizes_[h]);
        out_rows[h] = static_cast<uint64_t>(head_offsets_[h]) + (h3 % mod);
    }
}

bool PleStreamer::cache_lookup(uint64_t row_idx, uint8_t* dst) {
    if (cache_sets_.empty()) return false;
    CacheSet& set = cache_sets_[mix64(row_idx) & cache_mask_];
    for (int w = 0; w < 4; ++w) {
        if (set.ways[w].key == row_idx) {
            std::memcpy(dst, set.ways[w].data, 72);
            // Bump MRU age
            for (int k = 0; k < 4; ++k) {
                if (set.ways[k].age < set.ways[w].age) ++set.ways[k].age;
            }
            set.ways[w].age = 0;
            return true;
        }
    }
    return false;
}

void PleStreamer::cache_insert(uint64_t row_idx, const uint8_t* src) {
    if (cache_sets_.empty()) return;
    CacheSet& set = cache_sets_[mix64(row_idx) & cache_mask_];
    int victim = 0;
    uint8_t max_age = 0;
    for (int w = 0; w < 4; ++w) {
        if (set.ways[w].key == row_idx) {
            victim = w;
            break;
        }
        if (set.ways[w].key == UINT64_MAX) {
            victim = w;
            break;
        }
        if (set.ways[w].age >= max_age) {
            max_age = set.ways[w].age;
            victim = w;
        }
    }
    set.ways[victim].key = row_idx;
    std::memcpy(set.ways[victim].data, src, 72);
    for (int k = 0; k < 4; ++k) {
        if (k != victim && set.ways[k].age < 3) ++set.ways[k].age;
    }
    set.ways[victim].age = 0;
}

void PleStreamer::prefetch_batch_async(const int32_t* tokens,
                                       int32_t count,
                                       int32_t prev_m2,
                                       int32_t prev_m1,
                                       void* dst_unified_buf) {
    wait_ready();
    if (count <= 0) return;

    uint8_t* base = static_cast<uint8_t*>(dst_unified_buf);
    pending_reads_.clear();
    pending_reads_.reserve(static_cast<size_t>(count) * 16);

    uint64_t rows[16];
    for (int32_t i = 0; i < count; ++i) {
        int32_t t0 = tokens[i];
        int32_t t1 = (i >= 1) ? tokens[i - 1] : prev_m1;
        int32_t t2 = (i >= 2) ? tokens[i - 2] : (i == 1 ? prev_m1 : prev_m2);
        compute_row_indices(t2, t1, t0, rows);

        uint8_t* tok_dst = base + static_cast<size_t>(i) * bytes_per_token();
        for (int h = 0; h < 16; ++h) {
            uint8_t* row_dst = tok_dst + static_cast<size_t>(h) * 72;
            ++stat_lookups_;
            if (cache_lookup(rows[h], row_dst)) {
                ++stat_hits_;
            } else {
                pending_reads_.push_back({rows[h], row_dst});
            }
        }
    }

    stat_tokens_ += static_cast<uint64_t>(count);
    unique_reads_.clear();
    dup_copies_.clear();

    if (pending_reads_.empty()) {
        total_pending_ = 0;
        in_flight_ = false;
        return;
    }

    // Sort misses by ascending row_idx (NVMe LBA locality) and deduplicate identical rows
    std::sort(pending_reads_.begin(), pending_reads_.end(),
              [](const PendingRead& a, const PendingRead& b) { return a.row_idx < b.row_idx; });

    unique_reads_.reserve(pending_reads_.size());
    unique_reads_.push_back(pending_reads_[0]);
    for (size_t i = 1; i < pending_reads_.size(); ++i) {
        if (pending_reads_[i].row_idx == unique_reads_.back().row_idx) {
            dup_copies_.push_back({unique_reads_.back().dst, pending_reads_[i].dst});
        } else {
            unique_reads_.push_back(pending_reads_[i]);
        }
    }

    total_pending_ = unique_reads_.size();
    stat_reads_ += total_pending_;

    next_read_idx_.store(0, std::memory_order_relaxed);
    completed_reads_.store(0, std::memory_order_relaxed);
    in_flight_ = true;
    batch_start_ = std::chrono::steady_clock::now();

    {
        std::lock_guard<std::mutex> lk(mu_);
        ++job_epoch_;
    }
    cv_work_.notify_all();
}

void PleStreamer::wait_ready() {
    if (!in_flight_) return;

    auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() {
            return completed_reads_.load(std::memory_order_acquire) >= total_pending_;
        });
    }
    auto t1 = std::chrono::steady_clock::now();
    stat_wait_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Fan out deduplicated rows to duplicate token/head slots
    for (const auto& dc : dup_copies_) {
        std::memcpy(dc.dst, dc.src, 72);
    }

    // Insert newly fetched unique rows into hot-n-gram cache (lock-free, caller thread only)
    for (const auto& pr : unique_reads_) {
        cache_insert(pr.row_idx, pr.dst);
    }
    in_flight_ = false;
}

void PleStreamer::worker_loop(int /*worker_id*/) {
    uint64_t local_epoch = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&]() { return stop_ || job_epoch_ != local_epoch; });
            if (stop_) return;
            local_epoch = job_epoch_;
        }

        const size_t n = total_pending_;
        for (;;) {
            size_t idx = next_read_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            const auto& pr = unique_reads_[idx];
            off_t off = static_cast<off_t>(table_file_offset_ + pr.row_idx * 72ULL);
            size_t got = 0;
            bool ok = true;
            while (got < 72) {
                ssize_t r = ::pread(fd_, pr.dst + got, 72 - got, off + static_cast<off_t>(got));
                if (r > 0) {
                    got += static_cast<size_t>(r);
                } else if (r < 0 && errno == EINTR) {
                    continue;
                } else {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                std::memset(pr.dst, 0, 72);
                stat_io_errors_.fetch_add(1, std::memory_order_relaxed);
                if (!logged_io_error_.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "[q4metal] PLE pread failed at row %llu (errno=%d)\n",
                                 static_cast<unsigned long long>(pr.row_idx), errno);
                }
            }
            size_t done = completed_reads_.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (done == n) {
                auto t_done = std::chrono::steady_clock::now();
                double batch_ms = std::chrono::duration<double, std::milli>(t_done - batch_start_).count();
                std::lock_guard<std::mutex> lk(mu_);
                stat_io_ms_ += batch_ms;
                cv_done_.notify_one();
            }
        }
    }
}

PleStats PleStreamer::stats() const {
    return PleStats{
        stat_tokens_,
        stat_lookups_,
        stat_hits_,
        stat_reads_,
        stat_io_errors_.load(std::memory_order_relaxed),
        stat_wait_ms_,
        stat_io_ms_,
    };
}

void PleStreamer::reset_stats() {
    stat_tokens_ = 0;
    stat_lookups_ = 0;
    stat_hits_ = 0;
    stat_reads_ = 0;
    stat_io_errors_.store(0, std::memory_order_relaxed);
    logged_io_error_.store(false, std::memory_order_relaxed);
    stat_wait_ms_ = 0.0;
    stat_io_ms_ = 0.0;
}

}  // namespace q4metal
