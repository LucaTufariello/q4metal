# q4metal

A purpose-built, from-scratch inference engine written in C++20, Objective-C++, and raw Metal Shading Language for running **Qwen4-35B-A3B** (2-shard mixed `IQ3_S` GGUF) on **Apple M1 Pro** (16 GPU cores, 32 GB unified memory).

No external ML runtime dependencies.

## Highlights

- **Zero-copy weights:** Shard 1 (19.6 GB) is `mmap`-ed and wrapped in 16 KB-aligned `MTLBuffer` chunks (19.02 GB bound, excluding the 540 MB token embedding).
- **Direct-NVMe PLE streaming:** Shard 2 (11.5 GB per-layer token embedding table) is opened with `F_NOCACHE` and 0 bytes mapped, served by a 16-thread `pread` pool with a 64 MB 4-way LRU cache and double-buffered prefill prefetching.
- **Hybrid state cache:** FP32 recurrent states for 30 Gated-DeltaNet layers, `Q8_0` KV + compressed indexer cache for 10 QSA backbone layers and 1 MTP layer, with 4 recurrent-state slots for MTP rollback (~1.1 GB at 64K context).
- **Prefill:** `simdgroup_matrix` 8×8 hardware matrix-unit `64×64×32` `Q8_0` GEMM, bucket-sorted grouped MoE with threadgroup-staged `IQ3_S` codebooks, 1024-token chunks, and a 4-simdgroup GQA-8 sparse-attention kernel.
- **Decode:** Batch-specialized (B=1..4) `Q8_0` GEMV kernels, fused MoE gate/up/down and hyper-connection ops, split-K sparse attention, and a single-pass NEON top-K sampler.
- **Speculative decoding:** Uses the model's built-in MTP head with adaptive draft length (`Q4_0` draft head, exact `Q8_0` verification head).
- **OpenAI-compatible server:** Dependency-free HTTP/SSE server with prefix reuse, tool calls, streaming reasoning content, and a configurable `<think>` budget.

## Benchmarks (Apple M1 Pro, 32 GB)

Measured on 24 December 2026 against `llama.cpp` build `7b923e60a` (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) on the same 2-shard `IQ3_S` GGUF. Full report and methodology: [`docs/q4metal_performance.pdf`](docs/q4metal_performance.pdf) ([source](docs/q4metal_performance.typ)).

| Workload | `llama.cpp` | `q4metal` | Delta |
| --- | --- | --- | --- |
| Decode, no MTP (`tg128`) | 28.55 ± 0.29 tok/s | 37.41 / 37.32 tok/s | **+31%** |
| Decode + MTP (`draft=1`), code | 38.0 tok/s (mean of 3) | 50.39 tok/s | **+33%** |
| Decode + MTP (`draft=1`), prose | 34.0 tok/s (mean of 3) | 40.58 tok/s | **+19%** |
| Prefill ~512 tokens | 351.31 ± 1.45 tok/s | 331.8 tok/s (314.4–340.5) | −5.6% |
| Prefill ~1024 tokens | 369.33 ± 2.04 tok/s | 378.8 tok/s (375.4–381.3) | +2.6% |
| Prefill ~2048 tokens | 311.12 ± 14.21 tok/s | 387.7 tok/s (383.9–389.7) | **+24.6%** |

*Single machine, single model, single quantization. Sample sizes are small (see report for caveats).*

## Requirements

- Apple Silicon macOS (compiled with `-mcpu=apple-m1`)
- CMake ≥ 3.24, Ninja (or Make), Apple Clang with C++20 and Objective-C++
- Xcode / Metal toolchain (used to compile `kernels/*.metal` into `build/q4metal.metallib` offline)
- The 2-shard Qwen4-35B-A3B mixed `IQ3_S` GGUF model (Shard 2 is auto-discovered next to Shard 1)

## Build

```zsh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds `build/q4metal`, `build/q4metal.metallib` (when the Metal toolchain cryptex is available), and the test binaries.

## Usage

```zsh
# Start OpenAI-compatible HTTP/SSE server
./build/q4metal serve -m /path/to/shard1.gguf --ctx-size 65536 --mtp-max 1 --port 8080

# Run prefill & decode benchmark
./build/q4metal bench -m /path/to/shard1.gguf -p 2048 -n 128 --mtp-max 1

# Run greedy verification prompt
./build/q4metal verify -m /path/to/shard1.gguf -p "The capital of France is" -n 64 --mtp-max 1
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-m, --model <path>` | *(required)* | Path to Shard 1 GGUF (auto-discovers Shard 2 PLE) |
| `--metallib <path>` | auto-detected | Path to `q4metal.metallib` |
| `--alias <name>` | `qwen4-35b-mtp` | Model alias exposed on `/v1/models` |
| `--host <ip>` | `127.0.0.1` | Bind address |
| `--port <port>` | `8080` | Bind port |
| `--ctx-size <n>` | `65536` | Max QSA context size |
| `--mtp-max <0..3>` | `1` | Max MTP draft tokens (`0` disables MTP) |
| `--no-adaptive-mtp` | off | Keep fixed MTP draft length instead of adaptive |
| `--reasoning-budget <n>` | `16384` | Max tokens inside `<think>` (`-1` for unlimited) |
| `--preserve-reasoning` | off | Keep past assistant `<think>` blocks in history |
| `--no-reasoning-preserve` | on | Drop past assistant `<think>` blocks |
| `--ple-cache-mb <n>` | `64` | Hot-n-gram PLE RAM LRU cache size in MB |
| `-p, --prompt <val>` | `512` (bench) | Prompt token count (`bench`) or prompt text (`verify`) |
| `-n, --n-predict <n>` | `128` / `64` | Tokens to generate (`bench` / `verify`) |

### Server Endpoints

- `POST /v1/chat/completions` (streaming SSE and non-streaming)
- `POST /v1/completions`
- `GET /v1/models`
- `GET /health`

## Testing

All test binaries accept the Shard 1 GGUF path via the first CLI argument or the `Q4METAL_MODEL` environment variable:

```zsh
Q4METAL_MODEL=/path/to/shard1.gguf ctest --test-dir build --output-on-failure
```

Individual tests can also be invoked directly:

```zsh
./build/test_quant /path/to/shard1.gguf
```

| Test | What it checks |
| --- | --- |
| `test_gguf` | Parses both shards (912 tensors); Shard 2 opened with `F_NOCACHE`, nothing mapped |
| `test_quant` | Bit-exact dequantization vs `/opt/homebrew/lib/libggml-base.dylib` (optional) |
| `test_tokenizer` | Token IDs vs `/opt/homebrew/bin/llama-tokenize` and chat template |
| `test_ple_streamer` | Byte-exact NVMe reads, cold read latency, warm LRU cache hits |
| `test_metal_memory` | Fits weight tensors + 64K hybrid state cache in the GPU working set |
| `test_kernels` | Compiles all 36 Metal pipelines and checks outputs against CPU references |
| `test_parity` | Greedy token parity across MTP off, MTP = 1, and MTP = 2 |

## Repository Layout

```text
CMakeLists.txt
include/q4metal/   C++ headers (GGUF, quant, Metal runtime, KV cache, model, MTP, server, tokenizer)
src/               C++20 / Objective-C++ implementation and CLI entrypoint
kernels/           Raw Metal Shading Language kernels (GEMV, GEMM, MoE, QSA, DeltaNet, PLE, MTP)
tests/             Unit, kernel, memory, streaming, and parity tests
docs/              Performance report (Typst source and PDF)
```

## Known Limitations

- **Token-level differences vs `llama.cpp`:** Outputs are fluent and match initially on short prompts, but can diverge under greedy decoding due to small numerical differences.
- **MTP parity on longer prompts:** MTP on and off matched in `test_parity` (32 tokens) and on the prose prompt, but diverged after ~300 characters on the 128-token code prompt.
- **Cold first request in `verify` mode:** Without a warm-up pass, first-touch weight paging took 5.8–12.4 s on short prompts (`bench` warms up first).
- **Hardware/model scope:** Tuned specifically for Qwen4-35B-A3B (`IQ3_S`) on Apple M1 Pro.
