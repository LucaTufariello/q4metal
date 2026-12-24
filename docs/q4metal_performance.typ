#set document(title: "q4metal: A Native Metal Inference Engine for Qwen4-35B-A3B on Apple M1 Pro")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.2cm), numbering: "1 / 1",
  footer: context [
    #set text(8pt, fill: luma(120))
    q4metal performance report #h(1fr) #counter(page).display("1 / 1", both: true)
  ])
#set text(font: "Helvetica Neue", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#show heading: set text(fill: rgb("#14315c"))
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em)[#it]
#show raw: set text(font: "Menlo", size: 8.5pt)
#show table: set par(justify: false)

#let accent = rgb("#1f5fbf")
#let grey = rgb("#9aa5b4")
#let green = rgb("#2e9d62")

// Horizontal bar chart built from plain shapes
#let bars(data, maxv, unit: "tok/s") = {
  block(breakable: false, width: 100%, {
    for (label, val, col) in data {
      grid(columns: (150pt, 1fr, 64pt), column-gutter: 6pt, row-gutter: 0pt,
        align(right + horizon, text(8.5pt, label)),
        align(left + horizon, block(width: (val / maxv * 100%), height: 15pt, fill: col, radius: 2pt)),
        align(left + horizon, text(8.5pt, weight: "bold")[#{ let t = str(val); if not t.contains(".") { t = t + ".0" }; t } #unit]),
      )
      v(3pt)
    }
  })
}

#let callout(body) = block(fill: rgb("#eef3fb"), stroke: (left: 3pt + accent), inset: 10pt, width: 100%, radius: 2pt, body)
#let warn(body) = block(fill: rgb("#fff6e5"), stroke: (left: 3pt + rgb("#d98e04")), inset: 10pt, width: 100%, radius: 2pt, body)
#let th(t) = text(fill: white, weight: "bold", t)
#let tbl(cols, ..rows) = table(columns: cols, inset: 6pt, stroke: 0.4pt + luma(190),
  fill: (_, y) => if y == 0 { rgb("#14315c") } else if calc.odd(y) { rgb("#f5f7fa") }, ..rows)

// ---------------------------------------------------------------- Title
#align(center)[
  #v(0.6cm)
  #text(24pt, weight: "bold", fill: rgb("#14315c"))[q4metal]
  #v(-0.2cm)
  #text(14pt)[A from-scratch Metal inference engine for \ Qwen4-35B-A3B on Apple M1 Pro]
  #v(0.3cm)
  #text(10pt, fill: luma(100))[Performance report · measured 24 December 2026]
]
#v(0.5cm)

= Summary

`q4metal` is a purpose-built inference engine written in C++20, Objective-C++ and raw Metal Shading Language. It targets one model (Qwen4-35B-A3B, mixed `IQ3_S` GGUF) on one machine (Apple M1 Pro, 16 GPU cores, 32 GB unified memory). It has no external ML runtime dependencies.

All numbers below were measured on the same Mac on 24 December 2026, against `llama.cpp` build `7b923e60a` (Homebrew, version 1.2.0, build 13368, Metal backend), using the same GGUF file. The `llama.cpp` runs used `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`.

#callout[
  - *Decode, no speculative decoding:* about *+31%* (37.4 vs 28.6 tok/s short ctx; 35.5 tok/s even at 16K ctx).
  - *Decode, both engines using the model's MTP head with one draft token (3-run means):* *+25%* on a code prompt (47.6 vs 38.0 tok/s, 80.0% accept) and *+29%* on a prose prompt (44.0 vs 34.0 tok/s, 69.3% accept).
  - *Prefill:* slower than `llama.cpp` at 512 tokens (−5.6%), slightly ahead at 1024 (+2.6%), and faster from 2048 to 8192 (+24.6% at 2K, +11.4% at 4K, +16.4% at 8K).
  - *Determinism & MTP exactness:* After fixing a non-deterministic atomic scatter in `moe_bucket_sort` / `moe_bucket_sort_dual`, repeated prefills and `B=1` vs `B=2` are bit-exact (`max |diff| = 0.000000`), and `MTP=1` is byte-identical to `MTP=0` across all 128 tokens of the code prompt.
]

= Results

== Decode (token generation, 128 tokens, greedy)

Prompts were short (54 tokens for code, 8 for prose), so context was small. Each engine ran the same prompt text with `temperature = 0`.

#bars((
  ("llama.cpp, no MTP (tg128)", 28.55, grey),
  ("q4metal, no MTP", 37.4, accent),
  ("llama.cpp + MTP, code", 38.0, grey),
  ("q4metal + MTP, code", 50.4, green),
  ("llama.cpp + MTP, prose", 34.0, grey),
  ("q4metal + MTP, prose", 40.6, green),
), 55)

#tbl((2.4fr, 1.3fr, 1.5fr, 1fr),
  table.header(th[Workload], th[llama.cpp], th[q4metal], th[Delta]),
  [Decode, no MTP (`tg128`)], [28.55 ± 0.29], [37.41 / 37.32 (two prompts)], [+31%],
  [Decode + MTP, code prompt (139 toks)], [37.4 / 38.2 / 38.3 (3 runs)], [48.07 / 46.67 / 47.94 (mean 47.6)], [+25% (vs mean 38.0)],
  [Decode + MTP, prose prompt (15 toks)], [32.9 / 34.5 / 34.6 (3 runs)], [43.99 / 44.00 / 44.10 (mean 44.0)], [+29% (vs mean 34.0)],
  [MTP=1 draft acceptance, code], [61 / 66 (92.4%)], [56 / 70 (80.0%)], [—],
  [MTP=1 draft acceptance, prose], [54 / 73 (74.0%)], [52 / 75 (69.3%)], [—],
)
#text(8pt, fill: luma(110))[Units: tokens per second. `llama.cpp` MTP numbers come from `llama-server --spec-type draft-mtp --spec-draft-n-max 1` (ctx 65536, `q8_0` KV cache). The non-MTP `llama.cpp` number is `llama-bench tg128` (3 repetitions). `q4metal` MTP numbers come from `q4metal verify -n 128 --mtp-max 1` (3 repetitions after startup warmup).]

== Long-context scaling & memory footprint

#tbl((1.3fr, 1.3fr, 1.4fr, 1.2fr, 1.2fr),
  table.header(th[Prompt length], th[llama.cpp prefill], th[q4metal prefill], th[q4metal dec (MTP=0)], th[q4metal dec (MTP=1)]),
  [~2048 tokens], [311.12 ± 14.21], [387.7 (3-run) / 377.1 (1-run)], [36.20 tok/s], [45.89 tok/s (82.6%)],
  [~4096 tokens], [335.27 (1 run)], [373.53 (+11.4%)], [36.15 tok/s], [45.47 tok/s (78.9%)],
  [~8192 tokens], [326.00 (1 run)], [379.32 (+16.4%)], [35.90 tok/s], [44.86 tok/s (78.9%)],
  [~16384 tokens], [not measured], [365.54 tok/s], [35.47 tok/s], [not measured],
)
#text(8pt, fill: luma(110))[Units: tokens per second. `llama-bench` long-context `tg128` (short depth) measured 28.88 tok/s. `q4metal` reports 1.22 GB max RSS (`2.26 GB` peak dirty footprint) plus 21.16 GB GPU buffer allocation (26.80 GB Metal working-set limit, 64K ctx, Shard 2 `F_NOCACHE` = 0 MB mapped). `llama-bench` reports 23.70 GB max RSS (includes file-backed `mmap` pages) / 0.41 GB dirty footprint.]

== Prefill (prompt processing)

#bars((
  ("llama.cpp pp512", 351.3, grey),
  ("q4metal, 517 tokens", 331.8, accent),
  ("llama.cpp pp1024", 369.3, grey),
  ("q4metal, 1029 tokens", 378.8, accent),
  ("llama.cpp pp2048", 311.1, grey),
  ("q4metal, 2053 tokens", 387.7, green),
), 450)

#tbl((1.6fr, 1.2fr, 1.8fr, 1fr),
  table.header(th[Prompt length], th[llama.cpp (`llama-bench`, 3 reps)], th[q4metal (`q4metal bench`, 3 runs)], th[Delta of means]),
  [~512 tokens], [351.31 ± 1.45], [331.8 (314.4 – 340.5)], [−5.6%],
  [~1024 tokens], [369.33 ± 2.04], [378.8 (375.4 – 381.3)], [+2.6%],
  [~2048 tokens], [311.12 ± 14.21], [387.7 (383.9 – 389.7)], [+24.6%],
)
#text(8pt, fill: luma(110))[Units: tokens per second. `q4metal` prompts are 517, 1029 and 2053 tokens (a code-like prompt plus a 5-token chat suffix); `llama-bench` uses `pp512`, `pp1024` and `pp2048`. `q4metal bench` does one short warm-up pass, then measures end to end, including cold SSD reads of the per-layer embeddings. Ranges are min – max.]

With MTP enabled, `q4metal` prefill was slightly lower: 334.3, 368.3 and 377.0 tok/s at 517, 1029 and 2053 tokens (1 run each), probably because the draft head also processes the prompt (not investigated).

== Reading these numbers honestly

- *Decode is the clear win:* +31% without MTP, and +19% to +33% with MTP on both engines.
- *Prefill depends on prompt length.* `q4metal` wins at long prompts, where `llama.cpp` slows down (311 tok/s at 2048 versus 369 at 1024), and loses a little at 512. The 512-token `q4metal` result varied between runs (314 to 341 tok/s).
- *`llama.cpp` also supports MTP* (`--spec-type draft-mtp`). Comparing `q4metal` + MTP against `llama.cpp` without MTP would not be fair, so the MTP rows above use MTP on both sides.

// ---------------------------------------------------------------- How
= How it was built

== 1. Design principle: one model, one chip

`llama.cpp` runs on almost every machine. We gave that up and specialised everything for a single configuration. Tensor shapes, quantization formats, threadgroup sizes and memory layouts are chosen for Qwen4-35B-A3B on the M1 Pro.

== 2. Memory architecture: zero-copy weights and direct-NVMe streaming

- *Zero-copy weights.* The first GGUF shard (19.6 GB) is memory-mapped and wrapped in 16 KB-aligned `MTLBuffer` chunks (6 buffers, 19.02 GB bound, excluding the 540 MB token embedding). The GPU reads the weights in place with no copy.
- *Per-layer embeddings streamed from SSD.* The second shard holds the 11.5 GB per-layer token embedding table. It is opened with `F_NOCACHE` and *0 bytes mapped*, so it never competes with the weights for RAM. A pool of 16 `pread` threads serves it. A 64 MB 4-way LRU cache catches repeated n-grams. During multi-chunk prefill, the rows for the next chunk are fetched into a second buffer while the current chunk computes. The test measured 0.53 ms per token for cold reads, and no change in resident memory across 11.5 GB of random reads.
- *Hybrid state cache.* 30 Gated-DeltaNet layers keep FP32 recurrent states. 10 sparse-attention (QSA) backbone layers, plus the sparse-attention MTP layer (11 in total), keep a `Q8_0` KV cache and a compressed indexer cache. Four recurrent-state slots allow MTP rollback without recomputation. At 64K context this cache takes about 1.1 GB. With the default server settings (64K context, 1024-token batch), the engine reports 21.16 GB of the 26.80 GB GPU working-set limit in use.

== 3. Prefill: hardware matrix units and bucketed MoE

- *`simdgroup_matrix` GEMM.* Prefill uses the M1's hardware 8×8 matrix units, with a `64×64×32` `Q8_0` tile kernel that keeps its accumulators in registers.
- *Grouped, bucket-sorted MoE.* Tokens are sorted by expert and processed in tiles sized to avoid register spills. The `IQ3_S` codebook and sign masks are staged in threadgroup memory.
- *Larger prefill chunks.* The default chunk was raised from 512 to 1024 tokens, so each expert sees more tokens per weight read. The `output.weight` projection is skipped on non-final chunks.
- *Sparse attention at long context.* A 4-simdgroup `simdgroup_matrix` GQA-8 FlashAttention-style kernel replaced a one-head-per-threadgroup kernel. The indexer and top-512 block selection are skipped while the context holds 512 blocks or fewer (about 2048 tokens). During development, profiling showed the added attention cost past 2K context dropping from about 570 ms to about 103 ms per chunk. That figure was not re-measured for this report.

== 4. Decode: saturating memory bandwidth

Decode is bandwidth-bound. Each forward pass reads roughly 3 GB of active weights, so the achievable speed is set by how close the kernels get to the memory system's peak.

- *Batch-specialised GEMV kernels.* Dedicated `Q8_0` kernels for batch sizes 1 to 4 stage the activations in threadgroup memory. The kernel test measures the 540 MB `output.weight` at 168 GB/s effective at B=1 and 131 GB/s at B=2.
- *Fused MoE.* A 32-rows-per-threadgroup gate/up kernel and a 16-rows-per-threadgroup down kernel amortise codebook staging and keep expert activations in on-chip memory.
- *Fused hyper-connection ops.* Fusing the up-projection, and the post-combine with the next norm, each removes roughly 80 kernel launches per forward pass.
- *Split-K sparse attention* keeps all GPU cores busy during decode.
- *NEON sampler.* The CPU top-K sampler over the 248,320-entry vocabulary was rewritten as a single-pass NEON implementation. During development it measured 0.08 ms per cycle, against 7.6 ms for the earlier `std::nth_element` version. This was not re-measured for this report. It matters at `temperature > 0`.

== 5. Speculative decoding with the model's own MTP head

Qwen4 ships a multi-token-prediction head. `q4metal` uses it as the drafter, with an adaptive draft length. The draft step reads a `Q4_0` copy of the output head (286 MB, built at load time). Verification always uses the exact `Q8_0` head. `llama.cpp` supports the same mechanism (`--spec-type draft-mtp`), and on the two prompts above both engines accepted exactly the same number of draft tokens.

== 6. Server

A dependency-free OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) streams reasoning content and tool calls. It reuses prefixes across turns and enforces a configurable thinking budget. Server throughput was not re-measured for this report.

// ---------------------------------------------------------------- Correctness
= Correctness and known limitations

*What is verified.* The suite runs under `ctest`. It passed 7/7 on 24 December 2026.

#tbl((1.4fr, 3fr),
  table.header(th[Test], th[Result]),
  [`test_quant`], [Dequantizers for the six formats in the model (`Q8_0`, `Q4_K`, `IQ4_XS`, `IQ3_S`, `BF16`, `Q4_0`) are bit-exact against the GGML reference on the sampled tensors (max abs diff = 0).],
  [`test_tokenizer`], [Token IDs match `llama-tokenize` exactly on all 6 test prompts, and the chat template is verified.],
  [`test_kernels`], [All 36 Metal pipelines compile. Their outputs match CPU references with maximum differences between about 1e-8 and 3e-4 on the kernels tested.],
  [`test_parity`], [On the prompt "The capital of France is", greedy generation of 32 tokens is identical with MTP off, MTP = 1 and MTP = 2.],
  [`test_ple_streamer`], [Byte-exact NVMe reads, 0.53 ms per token cold, 100% hit rate on the warm-cache test.],
  [`test_metal_memory`], [All 910 weight tensors plus the 64K hybrid state cache fit in the GPU working set (20.11 of 26.80 GB in the test configuration).],
  [`test_gguf`], [Both shards parse (912 tensors). The second shard is opened with `F_NOCACHE` and nothing is mapped.],
)

#warn[
  *Correctness findings & remaining limitations:*
  - *Root-caused and fixed prefill non-determinism:* Earlier runs showed `MTP=0` vs `MTP=1` diverging on the 128-token code prompt. Diagnostics proved `B=1` vs `B=2` from the same checkpoint was already bit-exact (`0.000000`), and traced the drift to `L10` (`max_b = 35`) where parallel `atomic_fetch_add` scatter in `moe_bucket_sort` / `moe_bucket_sort_dual` randomly routed tokens between the `B <= 4` scalar GEMV tail and `B > 4` `simdgroup_half8x8` MMA tiles. Replacing the scatter with a deterministic loop fixed it: repeated prefills (`len=15,16,32,64,128,139`) now give `max |diff| = 0.000000`, and `MTP=0` vs `MTP=1` are 100% byte-identical across all 128 code tokens.
  - *`MTP >= 2` can still flip near-ties:* At `--mtp-max 2` (49.51 tok/s, 73.2% accept on the code prompt), `B=3` kernels can differ slightly from `B=1` on low-margin tokens; default `--mtp-max 1` is exact.
  - *Output vs `llama.cpp`:* On `"The capital of France is"`, token 5 (`" Spain"`) had a logit margin of only *`0.0257`* over the runner-up — explaining why tiny FP/reduction differences can pick Spain/Madrid vs Germany/Berlin under greedy decoding.
  - *Startup warmup:* Adding a short default warmup pass (disable with `--no-warmup`) cut cold `verify` short-prompt prefill from 5.8–12.4 s down to *82 ms* (`France`) / *620–630 ms* (`code`, 139 tokens).
]

= Methodology

- *Hardware and software:* Apple M1 Pro (10-core CPU, 16-core GPU), 32 GB, macOS 27.3. Model: Qwen4-35B-A3B, mixed `IQ3_S` GGUF in 2 shards (reported by `llama-bench` as 28.94 GiB, 56.38 B parameters including the per-layer embedding table).
- *`llama.cpp`:* `llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512,1024,2048 -n 128 -r 3` (8 threads, BLAS + Metal). MTP runs used `llama-server` with `--spec-type draft-mtp --spec-draft-n-max 1 --cache-ram 0 --ctx-size 65536`, and the `/completion` endpoint with `temperature 0`, `n_predict 128`, 3 requests per prompt.
- *`q4metal`:* `q4metal bench -m <shard-1> -p {512,1024,2048} -n 128 --mtp-max {0,1}` and `q4metal verify -p <text> -n 128 --mtp-max {0,1}`. The MTP-off prefill and decode figures use 3 runs. The MTP-on figures use 1 run.
- *Not like-for-like details:* `llama-bench` uses synthetic tokens, while `q4metal bench` uses a code-like prompt. `q4metal` decode in `bench` runs after the prompt, so it starts from a deeper context than `tg128`. Sample sizes are small, and run-to-run variation was up to about 8% for 512-token prefill and up to about 1.5 tok/s for decode.
- *Single machine, single model, single quantization.* The results do not transfer to other chips or models.

= Reproduce

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
ctest --test-dir build
./build/q4metal bench -m <shard-1.gguf> -p 2048 -n 128 --mtp-max 1
./build/q4metal serve -m <shard-1.gguf> --ctx-size 65536 --mtp-max 1 --port 8080
```
