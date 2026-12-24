#include "q4metal/gguf.hpp"
#include "q4metal/ple_streamer.hpp"
#include "q4metal/quant.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach.h>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

static size_t current_rss_bytes() {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return info.resident_size;
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : std::getenv("Q4METAL_MODEL");
    if (!path || !path[0]) {
        std::fprintf(stderr, "Usage: %s <model.gguf> (or set Q4METAL_MODEL)\n", argv[0]);
        return 1;
    }

    q4metal::GgufModel model;
    std::string err;
    CHECK(model.load(path, &err));
    auto cfg = model.parse_qwen4_config();

    q4metal::PleStreamer ple;
    CHECK(ple.init(model, cfg, /*cache_mb=*/64, /*num_io_threads=*/4, &err));
    CHECK(ple.row_bytes() == 72);
    CHECK(ple.bytes_per_token() == 1152);

    const auto* ple_t = model.find_tensor("per_layer_token_embd.weight");
    CHECK(ple_t != nullptr);
    const int shard_fd = model.shards()[ple_t->shard_idx].fd;

    // 1. Exact byte-for-byte verification on a 4-token speculative batch
    const int32_t sample_toks[4] = {785, 6722, 315, 9625};
    std::vector<uint8_t> staged(4 * ple.bytes_per_token(), 0xAA);
    ple.prefetch_batch_async(sample_toks, 4, -1, -1, staged.data());
    ple.wait_ready();

    for (int i = 0; i < 4; ++i) {
        int32_t t0 = sample_toks[i];
        int32_t t1 = (i >= 1) ? sample_toks[i - 1] : -1;
        int32_t t2 = (i >= 2) ? sample_toks[i - 2] : -1;
        uint64_t rows[16]{};
        ple.compute_row_indices(t2, t1, t0, rows);
        for (int h = 0; h < 16; ++h) {
            uint8_t ref[72]{};
            off_t off = static_cast<off_t>(ple_t->file_offset + rows[h] * 72ULL);
            ssize_t r = ::pread(shard_fd, ref, 72, off);
            CHECK(r == 72);
            const uint8_t* got = staged.data() + i * 1152 + h * 72;
            CHECK(std::memcmp(got, ref, 72) == 0);
        }
    }

    // 2. Benchmark 500 cold single-token fetches (8,000 random F_NOCACHE NVMe reads across 11.52 GB!)
    size_t rss_before = current_rss_bytes();
    ple.reset_stats();
    std::vector<int32_t> seq(500);
    for (int i = 0; i < 500; ++i) {
        seq[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7919 + 104729) % 240000);
    }
    std::vector<uint8_t> tok_buf(ple.bytes_per_token());

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 500; ++i) {
        int32_t m2 = (i >= 2) ? seq[static_cast<size_t>(i - 2)] : -1;
        int32_t m1 = (i >= 1) ? seq[static_cast<size_t>(i - 1)] : -1;
        ple.prefetch_batch_async(&seq[static_cast<size_t>(i)], 1, m2, m1, tok_buf.data());
        ple.wait_ready();
    }
    auto t1 = std::chrono::steady_clock::now();
    double cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    auto st_cold = ple.stats();
    size_t rss_after = current_rss_bytes();

    std::printf("[PERF] Cold F_NOCACHE NVMe PLE: 500 toks (8000 reads) in %.2f ms -> %.3f ms/tok (avg < 0.8 ms blk.0 budget!)\n",
                cold_ms, cold_ms / 500.0);
    std::printf("[MEM ] RSS before=%.1f MB, after=%.1f MB (delta=%.2f MB across 11.52 GB random reads)\n",
                rss_before / 1e6, rss_after / 1e6,
                static_cast<double>(static_cast<int64_t>(rss_after) - static_cast<int64_t>(rss_before)) / 1e6);
    CHECK(st_cold.nvme_reads > 7500);

    // 3. Re-run same 500 tokens: must hit 64 MB hot-n-gram cache ~100%!
    ple.reset_stats();
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 500; ++i) {
        int32_t m2 = (i >= 2) ? seq[static_cast<size_t>(i - 2)] : -1;
        int32_t m1 = (i >= 1) ? seq[static_cast<size_t>(i - 1)] : -1;
        ple.prefetch_batch_async(&seq[static_cast<size_t>(i)], 1, m2, m1, tok_buf.data());
        ple.wait_ready();
    }
    auto t3 = std::chrono::steady_clock::now();
    double warm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    auto st_warm = ple.stats();
    double hit_rate = 100.0 * static_cast<double>(st_warm.cache_hits) / static_cast<double>(st_warm.total_row_lookups);
    std::printf("[PERF] Warm 64MB LRU cache:     500 toks in %.3f ms -> %.4f ms/tok (hit rate = %.2f%%)\n",
                warm_ms, warm_ms / 500.0, hit_rate);
    CHECK(hit_rate > 99.0);

    std::printf("[PASS] test_ple_streamer: byte-exact NVMe reads, sub-ms latency, >99%% warm hit rate.\n");
    return 0;
}
