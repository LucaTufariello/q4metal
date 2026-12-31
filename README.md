# q4metal

A purpose-built, from-scratch inference engine written in C++20, Objective-C++, and raw Metal Shading Language for running **Qwen4-35B-A3B** (2-shard mixed `AD-IQ3_S` and Unsloth `UD-Q3_K_XL` GGUFs) on **Apple M1 Pro** (16 GPU cores, 32 GB unified memory).

No external ML runtime dependencies.

## Highlights

- **Zero-copy weights:** Shard 1 (~19.6 GB) is `mmap`-ed and wrapped in 16 KB-aligned `MTLBuffer` chunks (19.02–19.06 GB bound, excluding the token embedding; 20.92–21.21 GB total GPU alloc at 64K ctx vs 26.80 GB Metal limit).
- **Direct-NVMe PLE streaming:** Shard 2 (11.5 GB per-layer token embedding table, `Q4_0` or `IQ4_NL` 72-byte rows) is opened with `F_NOCACHE` and 0 bytes mapped, served by a 16-thread `pread` pool with a 64 MB 4-way LRU cache, double-buffered prefill prefetching, and ascending-`row_idx` LBA sorting + intra-batch deduplication (cutting `p=2048` NVMe reads by 76.9% and PLE wait from 149–164 ms to 39–56 ms).
- **Hybrid state cache:** FP32 recurrent states for 30 Gated-DeltaNet layers, `Q8_0` KV + compressed indexer cache for 10 QSA backbone layers and 1 MTP layer, with 4 recurrent-state slots for MTP rollback (~1.1 GB at 64K context).
- **Full `UD-Q3_K_XL` + `AD-IQ3_S` quant coverage:** Supports `Q8_0`, `Q6_K` (`output.weight`), `Q4_K` (all 40 backbone `ffn_down_exps` + MTP `blk.40`), `IQ4_XS`, `IQ3_S`, `Q4_0`, `IQ4_NL` (PLE + `token_embd`), `BF16` (`ple_key`/`ple_value`), and `F16` (`ple_conv1d`).
- **Prefill:** `simdgroup_matrix` 8×8 hardware matrix-unit `Q8_0`, `Q4_K`, and `BF16` GEMMs, bucket-sorted grouped MoE with threadgroup-staged `IQ3_S` codebooks, SWAR `Q4_K` unpack with `uint3`-preloaded scales, adaptive `BN=16`/`BN=32` grouped down dispatch (`n_tok >= 768`), 1024-token chunks, and a 4-simdgroup GQA-8 sparse-attention kernel.
- **Decode:** Batch-specialized (`B=1..4`) `Q8_0`, SWAR 2-byte-aligned `Q6_K` (`output.weight` 417 MB at 154.2 GB/s wall-clock / 170.5 GB/s GPU), `Q4_K`, and `BF16` GEMV kernels, loop-inverted `moe_down_r8_q4_K` (`B=1..4`), fused MoE gate/up/down and hyper-connection ops, split-K sparse attention, and a single-pass NEON top-K sampler.
- **Speculative decoding:** Uses the model's built-in MTP head with adaptive draft length (`Q4_0` shadow draft head built from `Q8_0` or `Q6_K`, exact `Q8_0`/`Q6_K` verification head).
- **OpenAI-compatible server:** Dependency-free HTTP/SSE server with prefix reuse, tool calls, streaming reasoning content, and a configurable `<think>` budget.

## Benchmarks (Apple M1 Pro, 32 GB)

### Unsloth `UD-Q3_K_XL` (31 December 2026)

Measured via `q4metal bench -n 128` at 64K context (`20.92 GB` GPU alloc at `mtp=0`, `21.21 GB` with MTP enabled, Shard 2 `F_NOCACHE` = 0 MB mapped).

| Prompt | `--mtp-max` | Prefill | Decode | MTP Accept | PLE Wait |
| --- | --- | --- | --- | --- | --- |
| `p=512` (517 toks) | `0` | 354.4 tok/s (1458.9 ms) | **37.5 tok/s** (3410.7 ms) | — | 38.7 ms (3,528 reads) |
| `p=512` (517 toks) | `1` | 343.3 tok/s (1505.9 ms) | **46.0 tok/s** (2785.8 ms) | 80.0% (56/70) | 36.6 ms (3,728 reads) |
| `p=512` (517 toks) | `2` | 343.5 tok/s (1505.1 ms) | **46.6 tok/s** (2746.6 ms) | 77.2% (71/92) | 68.4 ms (3,808 reads) |
| `p=512` (517 toks) | `3` | 342.7 tok/s (1508.7 ms) | **47.0 tok/s** (2721.7 ms) | 70.2% (80/114) | 47.6 ms (4,312 reads) |
| `p=2048` (2053 toks) | `0` | 388.2 tok/s (5288.8 ms) | **35.8 tok/s** (3577.2 ms) | — | 55.9 ms (4,128 reads) |
| `p=2048` (2053 toks) | `1` | 378.0 tok/s (5431.2 ms) | **40.4 tok/s** (3165.6 ms) | 70.3% (52/74) | 38.7 ms (4,448 reads) |
| `p=2048` (2053 toks) | `2` | 371.5 tok/s (5525.6 ms) | **42.6 tok/s** (3005.3 ms) | 69.1% (65/94) | 44.4 ms (4,520 reads) |
| `p=2048` (2053 toks) | `3` | 378.9 tok/s (5418.8 ms) | **41.5 tok/s** (3082.0 ms) | 60.0% (78/130) | 52.1 ms (4,848 reads) |

Compared to the initial unoptimized `UD-Q3_K_XL` port, SWAR `Q6_K` GEMV cut `output.weight` (417 MB) wall-clock latency in `test_kernels` from **5.34 → 2.71 ms** (`154.2 GB/s`) at `B=1`, **5.15 → 3.22 ms** at `B=2`, and **6.47 → 4.26 ms** at `B=4`. Combined with loop-inverted `moe_down_r8_q4_K` and PLE LBA sort/dedup, decode improved by **+9–11%** (`34.2 → 37.5 tok/s` at `p=512 mtp=0`, `42.2 → 46.6 tok/s` at `p=512 mtp=2`, `40.1 → 42.6 tok/s` at `p=2048 mtp=2`) and `p=2048` NVMe reads dropped from **17,848 → 4,128** (`−76.9%`). On the same machine, user-reported `llama.cpp` `UD-Q3_K_XL` runs averaged ~400 tok/s prefill and ~30 tok/s decode.

### Mixed `IQ3_S` (`AD-IQ3_S`, 24 December 2026)

Measured on 24 December 2026 against `llama.cpp` build `7b923e60a` (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) on the same 2-shard `IQ3_S` GGUF.

| Workload | `llama.cpp` | `q4metal` | Delta |
| --- | --- | --- | --- |
| Decode, no MTP (`tg128`) | 28.55 ± 0.29 tok/s | 37.41 / 37.32 tok/s | **+31%** |
| Decode + MTP (`draft=1`), code (3 runs) | 38.0 tok/s (mean) | 47.6 tok/s (46.7–48.1, 80% accept) | **+25%** |
| Decode + MTP (`draft=1`), prose (3 runs) | 34.0 tok/s (mean) | 44.0 tok/s (44.0–44.1, 69% accept) | **+29%** |
| Prefill ~512 tokens | 351.31 ± 1.45 tok/s | 331.8 tok/s (314.4–340.5) | −5.6% |
| Prefill ~1024 tokens | 369.33 ± 2.04 tok/s | 378.8 tok/s (375.4–381.3) | +2.6% |
| Prefill ~2048 tokens | 311.12 ± 14.21 tok/s | 387.7 tok/s (383.9–389.7) | **+24.6%** |
| Prefill ~4096 tokens | 335.27 tok/s (1 run) | 373.53 tok/s | **+11.4%** |
| Prefill ~8192 tokens | 326.00 tok/s (1 run) | 379.32 tok/s | **+16.4%** |
| Prefill ~16384 tokens | — | 365.54 tok/s | — |

At long context, `q4metal` decode holds steady at **36.2 / 36.2 / 35.9 / 35.5 tok/s** (no MTP) at 2K / 4K / 8K / 16K tokens, and **45.9 / 45.5 / 44.9 tok/s** (`--mtp-max 1`) at 2K / 4K / 8K tokens. Memory footprint: **1.22 GB max RSS** (`2.26 GB` dirty footprint) + **21.16 GB GPU alloc** (26.80 GB Metal limit, 64K ctx, Shard 2 `F_NOCACHE` = 0 MB mapped), vs `llama-bench` at **23.70 GB max RSS** (file-backed `mmap` + weights) / `0.41 GB` dirty footprint.

*Single machine, single model, single quantization.*

## Requirements

- Apple Silicon macOS (compiled with `-mcpu=apple-m1`)
- CMake ≥ 3.24, Ninja (or Make), Apple Clang with C++20 and Objective-C++
- Xcode / Metal toolchain (used to compile `kernels/*.metal` into `build/q4metal.metallib` offline)
- The 2-shard Qwen4-35B-A3B GGUF model (`AD-IQ3_S` or Unsloth `UD-Q3_K_XL`; Shard 2 is auto-discovered next to Shard 1)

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
| `--draft-head <q4_0\|q8_0>` | `q4_0` | MTP draft LM head quant (`q8_0` frees 286 MB; uses exact `Q8_0`/`Q6_K` draft head) |
| `--bn16-max-tok <n>` | `0` | Use `BN=16` grouped MoE GU when `n_tok <= n` (`0` = always `BN=32`) |
| `--reasoning-budget <n>` | `16384` | Max tokens inside `<think>` (`-1` for unlimited) |
| `--preserve-reasoning` | off | Keep past assistant `<think>` blocks in history |
| `--no-reasoning-preserve` | on | Drop past assistant `<think>` blocks |
| `--ple-cache-mb <n>` | `64` | Hot-n-gram PLE RAM LRU cache size in MB |
| `--no-warmup` | off | Skip startup warm-up pass (`serve`/`verify`/`bench`) |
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
| `test_kernels` | Compiles and verifies all 89 active Metal pipelines against CPU references |
| `test_parity` | Greedy token parity across MTP off, MTP = 1, and MTP = 2 |
| `test_synthetic` | Self-contained (no model needed) checkpoint & GPU kernel parity/microbenchmarks |

## Repository Layout

```text
CMakeLists.txt
include/q4metal/   C++ headers (GGUF, quant, Metal runtime, KV cache, model, MTP, server, tokenizer)
src/               C++20 / Objective-C++ implementation and CLI entrypoint
kernels/           Raw Metal Shading Language kernels (GEMV, GEMM, MoE, QSA, DeltaNet, PLE, MTP)
tests/             Unit, kernel, memory, streaming, and parity tests
```

## Known Limitations

- **Token-level differences vs `llama.cpp`:** On `"The capital of France is"`, token 5 (`" Spain"`) had only a `0.0257` logit margin, so tiny FP/reduction differences can pick different continuations under greedy decoding.
- **Deterministic prefill & `MTP=1` exactness:** Prefill (`len=15..139`) and `B=1` vs `B=2` are bit-exact (`0.000000` diff), and `--mtp-max 1` matched `MTP=0` exactly on both `AD-IQ3_S` (128 code tokens) and `UD-Q3_K_XL` (`test_parity`). Higher `--mtp-max >= 2` can still diverge slightly on low-margin tokens.
- **Hardware/model scope:** Tuned specifically for Qwen4-35B-A3B (`AD-IQ3_S` and `UD-Q3_K_XL`) on Apple M1 Pro.

## License

[MIT](LICENSE)
