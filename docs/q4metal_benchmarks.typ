#set page(width: 1200pt, height: 675pt, margin: (x: 48pt, y: 40pt), fill: rgb("#0f172a"))
#set text(font: "Helvetica Neue", fill: rgb("#e2e8f0"), size: 12pt)

#let llama = rgb("#64748b")
#let q4 = rgb("#38bdf8")
#let q4mtp = rgb("#34d399")
#let muted = rgb("#94a3b8")
#let card = rgb("#1e293b")
#let border = rgb("#334155")

#let fmt1(v) = {
  let s = str(v)
  if s.contains(".") { s } else { s + ".0" }
}

#let bar-row(label, v1, v2, maxv, delta, c2: q4) = {
  grid(
    columns: (118pt, 1fr, 66pt),
    column-gutter: 12pt,
    align: (right + horizon, left + horizon, left + horizon),
    text(size: 11pt, weight: "medium", fill: rgb("#cbd5e1"), label),
    stack(
      dir: ttb,
      spacing: 4pt,
      grid(
        columns: (auto, auto),
        column-gutter: 7pt,
        align: left + horizon,
        block(width: (v1 / maxv * 215pt), height: 11pt, fill: llama, radius: 2pt),
        text(size: 9.5pt, fill: muted)[#fmt1(v1)],
      ),
      grid(
        columns: (auto, auto),
        column-gutter: 7pt,
        align: left + horizon,
        block(width: (v2 / maxv * 215pt), height: 11pt, fill: c2, radius: 2pt),
        text(size: 9.5pt, weight: "bold", fill: c2)[#fmt1(v2)],
      ),
    ),
    text(size: 11pt, weight: "bold", fill: if delta.starts-with("+") { q4mtp } else { rgb("#fbbf24") }, delta),
  )
}

#let single-row(label, v, maxv, note, c: q4mtp) = {
  grid(
    columns: (118pt, 1fr, 66pt),
    column-gutter: 12pt,
    align: (right + horizon, left + horizon, left + horizon),
    text(size: 11pt, weight: "medium", fill: rgb("#cbd5e1"), label),
    grid(
      columns: (auto, auto),
      column-gutter: 7pt,
      align: left + horizon,
      block(width: (v / maxv * 215pt), height: 12pt, fill: c, radius: 2pt),
      text(size: 9.5pt, weight: "bold", fill: c)[#fmt1(v)],
    ),
    text(size: 9.5pt, fill: muted, note),
  )
}

// Header
#grid(
  columns: (1fr, auto),
  align: (left + horizon, right + horizon),
  stack(
    dir: ttb,
    spacing: 14pt,
    text(size: 30pt, weight: "bold", fill: white)[q4metal #text(fill: q4)[vs llama.cpp]],
    text(size: 13pt, fill: muted)[Qwen4-35B-A3B (mixed IQ3_S, 28.94 GiB / 56.4 B total) · Apple M1 Pro · 16 GPU cores · 32 GB],
  ),
  block(fill: card, stroke: 1pt + border, radius: 8pt, inset: (x: 14pt, y: 8pt))[
    #stack(
      dir: ltr,
      spacing: 14pt,
      stack(dir: ltr, spacing: 5pt, align(horizon, block(width: 10pt, height: 10pt, fill: llama, radius: 2pt)), text(size: 10.5pt, fill: muted)[llama.cpp (7b923e60a)]),
      stack(dir: ltr, spacing: 5pt, align(horizon, block(width: 10pt, height: 10pt, fill: q4, radius: 2pt)), text(size: 10.5pt, fill: rgb("#e2e8f0"))[q4metal]),
      stack(dir: ltr, spacing: 5pt, align(horizon, block(width: 10pt, height: 10pt, fill: q4mtp, radius: 2pt)), text(size: 10.5pt, fill: rgb("#e2e8f0"))[q4metal + MTP]),
    )
  ],
)

#v(24pt)

// Two main chart panels
#grid(
  columns: (1fr, 1fr),
  column-gutter: 24pt,

  block(width: 100%, fill: card, stroke: 1pt + border, radius: 12pt, inset: 22pt)[
    #text(size: 16pt, weight: "bold", fill: white)[Decode Throughput (tok/s)]
    #v(2pt)
    #text(size: 10pt, fill: muted)[128 tokens, greedy · MTP uses draft=1 on BOTH engines]
    #v(18pt)
    #stack(
      dir: ttb,
      spacing: 18pt,
      bar-row("No MTP (tg128)", 28.6, 37.4, 54, "+31%", c2: q4),
      bar-row("MTP=1 · Code", 38.0, 47.6, 54, "+25%", c2: q4mtp),
      bar-row("MTP=1 · Prose", 34.0, 44.0, 54, "+29%", c2: q4mtp),
      single-row("4K ctx · MTP=1", 45.5, 54, "79% acc", c: q4mtp),
      single-row("8K ctx · MTP=1", 44.9, 54, "79% acc", c: q4mtp),
    )
    #v(14pt)
    #text(size: 9pt, fill: muted)[q4metal 16K ctx decode (no MTP): 35.5 tok/s (−2% vs 2K). llama.cpp 4K/8K MTP not measured.]
  ],

  block(width: 100%, fill: card, stroke: 1pt + border, radius: 12pt, inset: 22pt)[
    #text(size: 16pt, weight: "bold", fill: white)[Prefill Throughput (tok/s)]
    #v(2pt)
    #text(size: 10pt, fill: muted)[End-to-end prompt processing · q4metal includes cold F_NOCACHE PLE reads]
    #v(18pt)
    #stack(
      dir: ttb,
      spacing: 18pt,
      bar-row("~512 tokens", 351.3, 331.8, 420, "−5.6%", c2: q4),
      bar-row("~1024 tokens", 369.3, 378.8, 420, "+2.6%", c2: q4),
      bar-row("~2048 tokens", 311.1, 387.7, 420, "+24.6%", c2: q4mtp),
      bar-row("~4096 tokens", 335.3, 373.5, 420, "+11.4%", c2: q4mtp),
      bar-row("~8192 tokens", 326.0, 379.3, 420, "+16.4%", c2: q4mtp),
    )
  ],
)

#v(22pt)

// Bottom highlight strip
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  column-gutter: 16pt,
  block(width: 100%, height: 88pt, fill: card, stroke: 1pt + border, radius: 10pt, inset: 14pt)[
    #text(size: 20pt, weight: "bold", fill: q4mtp)[0 MB mapped]
    #v(4pt)
    #text(size: 9.5pt, fill: muted)[11.5 GB PLE table streamed via F_NOCACHE pread pool]
  ],
  block(width: 100%, height: 88pt, fill: card, stroke: 1pt + border, radius: 10pt, inset: 14pt)[
    #text(size: 20pt, weight: "bold", fill: q4)[21.16 GB GPU]
    #v(4pt)
    #text(size: 9.5pt, fill: muted)[Fits 64K ctx in 26.8 GB Metal working-set limit]
  ],
  block(width: 100%, height: 88pt, fill: card, stroke: 1pt + border, radius: 10pt, inset: 14pt)[
    #text(size: 20pt, weight: "bold", fill: q4mtp)[0.000000 diff]
    #v(4pt)
    #text(size: 9.5pt, fill: muted)[Deterministic prefill + byte-exact MTP=0 vs MTP=1 (128 tok)]
  ],
  block(width: 100%, height: 88pt, fill: card, stroke: 1pt + border, radius: 10pt, inset: 14pt)[
    #text(size: 20pt, weight: "bold", fill: white)[0 ML deps]
    #v(4pt)
    #text(size: 9.5pt, fill: muted)[C++20, Obj-C++ & raw Metal · MIT licensed]
  ],
)

#v(14pt)
#text(size: 9.5pt, fill: rgb("#64748b"))[github.com/LucaTufariello/q4metal · Measured 24 Dec 2026 on macOS 27.3 · llama.cpp flags: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 · q4metal MTP=1 values are means of 3 identical runs.]
