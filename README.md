# Muse-Glimmer-1.5-30B EXL3 (4.0 & 3.0 bpw `mcg`) + DFlash-2 on Apple M5 Ultra

Turnkey local serving recipe for **[`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg)** (default, **20.32 GiB**) and **[`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg)** (compact drop-in, **17.39 GiB**) — EXL3 `mcg` quantizations of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) — with Meta's official **DFlash-2 speculative drafter** ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), auto-quantized to Metal 4 NAX Q4 + shared Q6 `lm_head` at load), verbatim **BF16 50-layer ViT-G/14 vision + video + PDF**, and **1,048,576-token native context** on **Apple Silicon (Metal 4 NAX)** via [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3).

At **20.32 GiB** on disk (3.2x smaller than 65.5 GiB BF16), the default EXL3 4.0 bpw checkpoint delivers **177.6 tok/s** average speculative throughput across 4 domains (**203.0 tok/s** code, **344.1 tok/s** structured, **4/4 EXACT** 0-ULP greedy parity), **1,412–1,491 tok/s** flat cold prefill from 4K to 35K tokens via Metal 4 NAX FlashAttention, **1,343.0 tok/s** agentic turn-1 prefill (**19.6s** total Hermes session), **10/10** logic (thinking off & on), **50/57 (87.7%)** MMLU-57, **49/50 (98.0%)** GSM8K-50, and **6/6** vision. The **17.39 GiB** 3.0 bpw checkpoint hits **173.5 tok/s** average (**229.9 tok/s** code, **288.5 tok/s** structured, **485.1 tok/s** ruler code, **4/4 EXACT**), **1,359.7 tok/s** agentic prefill (**19.3s** total), **10/10** logic, **49/50** GSM8K-50, and **6/6** vision.

- **Latest 4.0 bpw Qualification Run:** [`20261219-043337-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-043337-quick/)
- **Latest 3.0 bpw Qualification Run:** [`20261219-044541-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-3bpw-mcg-m5/20261219-044541-quick/)
- **Recipe Hub Page:** [`recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/`](https://recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/)
- **Hugging Face Checkpoints:** [`4.0 bpw mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) (`b2480ded3de77a03ae06a054f95e92229fcba715`) · [`3.0 bpw mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg) (`470216209f3e3606a9a301ea573059412c0cdc96`)
- **Official DFlash-2 Drafter:** [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`f8417c127ef82fd30337acd210ea2a89c9f9f65c`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/commit/84db06e7acb6656cfc57e47ab7bce28bdbb6d451) (`feat/muse-glimmer-metal-exl3` @ `84db06e7acb6656cfc57e47ab7bce28bdbb6d451`)

## At a Glance

| Property | Value |
|---|---|
| Target hardware | Apple M5 Ultra (512 GB unified, macOS); runs on any Metal 4 Apple Silicon Mac with >= 64 GB unified memory (>= 32 GB with 3.0 bpw or reduced `--context`) |
| Checkpoints | **4.0 bpw `mcg` (default):** **20.32 GiB** (6 shards, 21.45 dB mean SNR) · **3.0 bpw `mcg`:** **17.39 GiB** (5 shards, 15.62 dB mean SNR); both preserve verbatim BF16 embeddings, norms, and 50L ViT-G/14 vision tower |
| Speculative drafter | Official 5-layer DFlash-2 (`block_size=16`, taps `[1, 13, 25, 37, 49]`), load-time asymmetric Q4 NAX drafter layers (`1.48 GiB`) + 0-ULP shared Q6 NAX `lm_head` (`1.05 GiB`, `4.9 ms` draft) |
| Default endpoint | `http://0.0.0.0:8888/v1` (OpenAI-compatible `/v1/chat/completions`, API key `apikey`) |
| Context & concurrency | **1,048,576 tokens** native (3:1 sliding-2048 RoPE / full NoPE; ~13 GiB KV/stream), `--parallel 2`, `16 GiB` prefix cache |
| Sampling defaults | Upstream `generation_config.json`: `temperature=1.0`, `top_p=0.95`, `top_k=64` |
| Standalone speed (M5 Ultra) | **4.0 bpw:** **45.8** plain / **133.6 tok/s** spec (`0/64` mismatches) · **3.0 bpw:** **47.1** plain / **118.1 tok/s** spec (`0/64` mismatches) |
| Served speed (speculative) | **4.0 bpw:** **177.6 tok/s** avg (**203.0** code · **344.1** structured) · **3.0 bpw:** **173.5 tok/s** avg (**229.9** code · **288.5** structured) — **4/4 EXACT** parity |
| Cold prefill (4K -> 35K) | **1,412–1,520 tok/s** flat via Metal 4 NAX FlashAttention + swizzled 64x128x256 FP16 NAX GEMM |
| Agentic Hermes (12K -> 22K) | **4.0 bpw:** PASS (**1,343.0 tok/s** prefill, **19.6s**) · **3.0 bpw:** PASS (**1,359.7 tok/s** prefill, **19.3s**) |
| Qualification scores | **4.0 bpw:** Logic **10/10** off & on · MMLU **50/57 (87.7%)** · GSM8K **49/50 (98.0%)** · Vision **6/6** · **3.0 bpw:** Logic **10/10** off & on · MMLU **47/57 (82.5%)** · GSM8K **49/50 (98.0%)** · Vision **6/6** |

## Quickstart

Requirements: macOS on Apple Silicon with Metal 4, Python 3.11+, Xcode Command Line Tools (`xcrun metal`), CMake, and Zig 0.17.0 (in `~/.local/bin/zig` or `PATH`).

```bash
git clone https://github.com/cantkow/muse-glimmer-15-30b-exl3-m5-ultra.git
cd muse-glimmer-15-30b-exl3-m5-ultra

# Validate configuration and inspect the resolved serve command
python3 -m mac validate

# Download pinned EXL3 4.0 bpw checkpoint + official DFlash-2 drafter, build TensorFold Metal 4, and start on 0.0.0.0:8888
python3 -m mac up

# Check health, memory, and served model capabilities
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain the difference between sliding-window RoPE and full NoPE attention in 3 bullet points."
```

To use the smaller **EXL3 3.0 bpw (`17.39 GiB`)** checkpoint, copy `local.example.toml` to `local.toml` (git-ignored) and uncomment:

```toml
[model]
repo = "BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg"
revision = "470216209f3e3606a9a301ea573059412c0cdc96"
```

### Common Commands

```bash
python3 -m mac up                  # download + build (if needed) + start server on 0.0.0.0:8888
python3 -m mac up --foreground     # run in foreground (useful for launchd or debugging)
python3 -m mac down                # stop the server
python3 -m mac status              # PID, memory, and /v1/models health
python3 -m mac logs -n 80          # tail recent server logs
python3 -m mac build               # build pinned TensorFold binary + xgrammar + vision codecs + PDFium
python3 -m mac download            # pre-download pinned EXL3 checkpoint + DFlash-2 drafter
python3 -m mac command             # print exact tensorfold-native serve command
python3 -m mac launchd             # generate a macOS LaunchAgent plist under tf_cache
```

## Verified Benchmarks (`recipe-harness --plan quick`)

All results below are from [`20261219-043337-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-043337-quick/) (4.0 bpw) and [`20261219-044541-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-3bpw-mcg-m5/20261219-044541-quick/) (3.0 bpw) on **1x Apple M5 Ultra (512 GB unified)**, TensorFold `84db06e7a`, serving with `--context 1048576 --parallel 2 --prompt-cache-gib 16 --vision --vision-pdf --drafter Muse-Glimmer-1.5-30B-assistant --temperature 1.0 --top-p 0.95 --top-k 64`.

### BF16 vs EXL3 4.0 bpw (`mcg`) vs EXL3 3.0 bpw (`mcg`)

| Benchmark | BF16 + DFlash-2 (`65.5 GiB`) | EXL3 4.0 bpw `mcg` (`20.32 GiB`) | EXL3 3.0 bpw `mcg` (`17.39 GiB`) |
|---|---:|---:|---:|
| **Logic (thinking off, 2 streams)** | 10/10 (18.1 tok/s) | **10/10** (93.4 tok/s avg, peak 125.0) | **10/10** (83.2 tok/s avg, peak 135.6) |
| **Logic (thinking on, 2 streams)** | 10/10 (15.7 tok/s) | **10/10** (82.5 tok/s avg, peak 113.8) | **10/10** (81.2 tok/s avg, peak 104.7) |
| **MMLU-57** (1/subject, seed 2026) | 48/57 (84.2%, 14.3 tok/s) | **50/57 (87.7%, 59.8 tok/s)** | **47/57 (82.5%, 60.5 tok/s)** |
| **GSM8K-50** | 50/50 (100.0%, 19.6 tok/s) | **49/50 (98.0%, 93.1 tok/s)** | **49/50 (98.0%, 94.1 tok/s)** |
| **Vision (6-case)** | 6/6 (36.7 tok/s) | **6/6 (76.5 tok/s)** | **6/6 (72.2 tok/s)** |
| **Structured outputs** | 18/18 obey, 12/12 parity | **18/18 obey, 12/12 `drafted == plain`** | **18/18 obey, 12/12 `drafted == plain`** |
| **Speculative (4-domain avg)** | 47.6 tok/s (4/4 exact) | **177.6 tok/s (4/4 EXACT)** | **173.5 tok/s (4/4 EXACT)** |
| **Sampling (seeded determinism)** | 9/9 exact | **9/9 exact (repeat + undrafted)** | **9/9 exact (repeat + undrafted)** |
| **Agentic-Hermes (12K -> 22K tok)** | PASS (993.4 tok/s, 28.0s) | **PASS (1,343.0 tok/s, 19.6s)** | **PASS (1,359.7 tok/s, 19.3s)** |
| **500-word story (thinking)** | PASS (55.5 tok/s) | **PASS (116.9 tok/s, 500w)** | **PASS (109.0 tok/s, 500w)** |
| **Chained 4-turn** | 4/4 PASS (41.8 tok/s story) | **4/4 PASS (82.8 tok/s story)** | **4/4 PASS (101.3 tok/s story)** |
| **Ruler c=1 (code / structured)** | 76.0 / 35.6 tok/s | **240.7 / 160.6 tok/s** | **485.1 / 159.7 tok/s** |
| **Warm TTFT (`Hello there`)** | 2,797 ms | **271 ms** | **164 ms** |

### Speculative Decoding Parity (Drafted vs Plain)

| Domain | 4.0 bpw Drafted / Plain (Speedup) | 3.0 bpw Drafted / Plain (Speedup) | Greedy Parity |
|---|---:|---:|---|
| `prose` | **83.3** / 58.1 tok/s (**1.43x**) | **88.3** / 60.2 tok/s (**1.47x**) | **EXACT** |
| `code` | **203.0** / 103.2 tok/s (**1.97x**) | **229.9** / 100.2 tok/s (**2.29x**) | **EXACT** |
| `structured` | **344.1** / 77.2 tok/s (**4.46x**) | **288.5** / 67.9 tok/s (**4.25x**) | **EXACT** |
| `list` | **79.9** / 41.8 tok/s (**1.91x**) | **87.2** / 42.9 tok/s (**2.03x**) | **EXACT** |
| **Average** | **177.6** / 70.1 tok/s (**2.53x**) | **173.5** / 67.8 tok/s (**2.56x**) | **4/4 EXACT** |

### Cold Prefill Throughput (Server Telemetry, Metal 4 NAX FlashAttention)

| Prompt Length | 4.0 bpw Server TTFT (Prefill) | 3.0 bpw Server TTFT (Prefill) |
|---:|---:|---:|
| ~4.5K (~4.4K new) | 3.12 s (**1,412 tok/s**) | 3.10 s (**1,414 tok/s**) |
| ~8.9K (~8.7K new) | 5.99 s (**1,454 tok/s**) | 5.82 s (**1,508 tok/s**) |
| ~12.0K (`agentic-hermes` turn 1) | 8.64 s (**1,388 tok/s** server / 1,343 client) | 8.54 s (**1,403 tok/s** server / 1,360 client) |
| ~17.6K (~17.5K new) | 11.75 s (**1,491 tok/s**) | 11.49 s (**1,520 tok/s**) |
| ~35.1K (~35.0K new) | 23.57 s (**1,483 tok/s**) | 23.52 s (**1,490 tok/s**) |

*(Note: Muse Glimmer's `chat_template.jinja` has a fixed 149-token system prompt and begins assistant turns with `to=self` reasoning tokens even at `reasoning_effort="low"`, so `recipe-harness`'s `max_tokens=8` `prefill` probe and 256-token `ruler` prose/list cells record `ttft=null` / empty content identically to BF16; actual server-side cold prefill timings and `agentic-hermes` turn-1 prefill are reported above.)*

## Architecture & Engine Highlights

- **Fused Metal 4 NAX EXL3 Kernels (`mg_exl3.metal`):**
  - Cross-sublayer fused `rot_out + Gemma post-norm + residual add + next Gemma pre-norm + EXL3 rot_in` (eliminating 103 full-GPU barriers and 103 single-core norm dispatches per forward pass), plus fused `sigmoid(gate) * attn + rot_in` and `rot_out(Gate, Up) + SwiGLU + rot_in(Down)` (over 620 barriers eliminated per round).
  - Shared-`suh` fused `QKVG` and `Gate/Up` NAX kernels, `sk1` L2-resident `o_proj` + 4-way split-K NAX `mlp_down`, pure-32-bit `MgExl3Dec<3u>` 3bpw decoder, and `deq_f16 + swizzled 64x128x256 FP16 NAX GEMM` for wide prefill (`rows >= 64`).
- **Load-Time Metal 4 NAX Asymmetric Q4 DFlash-2 Drafter (`mg_df_q4.metal`):**
  - Quantizes the 5-layer BF16 drafter + `fc` to group-64 asymmetric Q4 NAX (`1.48 GiB`) on GPU at load (~30 ms), with contiguous K-slicing, fused `QKV` / `Gate+Up`, fused FP16 `conv_prep` / `SwiGLU` / `RMSNorm`, and fused 15-row Q6 NAX `lm_head + softcap + Top-16` (`4.9 ms` draft latency, 3.6x faster than BF16).
- **0-ULP Shared Q6 NAX Target `lm_head` (`mg_df_q6.metal`):**
  - Target EXL3 verification borrows the drafter's `1.05 GiB` Q6 NAX `lm_head` (zero extra RAM; cuts target `lm_head` bandwidth 2.6x vs BF16) using a 16-row tiled 0-ULP kernel (`mg_q6_nax_lm_head_f32`), combined with constant split-K FlashDecoding (`16` splits full, `4` splits sliding) to guarantee bit-exact parity (`4/4` greedy, `12/12` structured, `9/9` seeded sampling).
- **Metal 4 NAX FlashAttention Prefill (`mg_attn_nax*.metal`):** Native `RT=32` NAX FlashAttention for both full NoPE and sliding-2048 ring layers delivers flat **1,412–1,520 tok/s** cold prefill from 4K to 35K tokens.
- **Multimodal & Native 1M Context:** Verbatim BF16 50-layer ViT-G/14 perception encoder (PNG/JPEG/WebP/video/PDF via pinned codecs & PDFium), 3:1 sliding-2048 RoPE (theta=500K) + full NoPE KV cache, and native `<atem:function_calls>` tool parsing.

## Pinned Artifacts

| Component | Repository / Source | Pinned Revision |
|---|---|---|
| EXL3 4.0 bpw `mcg` Checkpoint (default) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) | `b2480ded3de77a03ae06a054f95e92229fcba715` |
| EXL3 3.0 bpw `mcg` Checkpoint (optional) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg) | `470216209f3e3606a9a301ea573059412c0cdc96` |
| Base Model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| Official DFlash-2 Drafter | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |
| Engine (`TensorFold`) | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3) (`feat/muse-glimmer-metal-exl3`) | `84db06e7acb6656cfc57e47ab7bce28bdbb6d451` |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Recipe code is licensed under the **Apache 2.0 License** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Model weights and drafter weights are governed by the upstream Apache 2.0 license and usage policy from Meta.
