# Muse-Glimmer-1.5-30B EXL3 4.0 bpw (`mcg`) + DFlash-2 on Apple M5 Ultra

Turnkey local serving recipe for **[`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg)** (EXL3 4.0 bpw `mcg` quantization of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)) with Meta's official **DFlash-2 speculative drafter** ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), auto-quantized to Metal 4 NAX Q6 at load), verbatim **BF16 50-layer ViT-G/14 vision + video + PDF**, and **1,048,576-token native context** on **Apple Silicon (Metal 4 NAX)** via [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3).

At **20.32 GiB** on disk (3.2x smaller than the 65.5 GiB BF16 checkpoint), this recipe delivers **149.2 tok/s** average speculative throughput across 4 domains (**170.2 tok/s** code, **276.6 tok/s** structured, **4/4 EXACT** 0-ULP greedy parity), **1,455–1,541 tok/s** flat cold prefill from 4K to 35K tokens via Metal 4 NAX FlashAttention, **1,312.5 tok/s** agentic turn-1 prefill (**20.0s** total Hermes session), **10/10** logic (both thinking off and on), **48/57 (84.2%)** MMLU-57, **49/50 (98.0%)** GSM8K-50, **6/6** vision, and **5/5** `<atem:function_calls>` tool calling.

- **Latest Verified Qualification Run:** [`20261219-022446-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-022446-quick/)
- **Recipe Hub Page:** [`recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/`](https://recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/)
- **Hugging Face Checkpoint:** [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) (`63e28a23453c87ec1ee9ae75b04b7f555d1c059e`)
- **Official DFlash-2 Drafter:** [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`f8417c127ef82fd30337acd210ea2a89c9f9f65c`)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/commit/f2dd68f2078829b1cf1c681247ebcd3639567e5a) (`feat/muse-glimmer-metal-exl3` @ `f2dd68f2078829b1cf1c681247ebcd3639567e5a`)

## At a Glance

| Property | Value |
|---|---|
| Target hardware | Apple M5 Ultra (512 GB unified, macOS); runs on any Metal 4 Apple Silicon Mac with >= 64 GB unified memory (>= 32 GB with reduced `--context`) |
| Checkpoint size | **20.32 GiB** (6 safetensors shards; 416 EXL3 4.0 bpw `mcg` matrices @ **21.45 dB** mean SNR + verbatim BF16 embeddings, `lm_head`, norms, and 50L ViT-G/14 vision tower) |
| Speculative drafter | Official 5-layer DFlash-2 (`block_size=16`, taps `[1, 13, 25, 37, 49]`), load-time Metal 4 NAX Q6 (`5.5 ms` draft), **0-ULP bit-exact** greedy & seeded parity |
| Default endpoint | `http://0.0.0.0:8888/v1` (OpenAI-compatible `/v1/chat/completions`, API key `apikey`) |
| Context & concurrency | **1,048,576 tokens** native (3:1 sliding-2048 RoPE / full NoPE; ~13 GiB KV/stream), `--parallel 2`, `16 GiB` prefix cache |
| Sampling defaults | Upstream `generation_config.json`: `temperature=1.0`, `top_p=0.95`, `top_k=64` |
| Standalone speed | **41.2 tok/s** plain · **119.4 tok/s** with Q6 NAX DFlash-2 (**0/64** mismatches) |
| Served speed (speculative) | **149.2 tok/s** 4-domain avg (**170.2** code · **276.6** structured · **4/4 EXACT** parity) |
| Cold prefill (4K -> 35K) | **1,455–1,541 tok/s** flat via Metal 4 NAX FlashAttention |
| Agentic Hermes (12K -> 22K) | **PASS** — **1,312.5 tok/s** cold turn-1 prefill, **88.4%** warm cache, **20.0s** total |
| Qualification scores | Logic **10/10** off & **10/10** on · MMLU-57 **48/57 (84.2%)** · GSM8K-50 **49/50 (98.0%)** · Vision **6/6** · Tools **5/5** · Structured **18/18 (12/12 parity)** |

## Quickstart

Requirements: macOS on Apple Silicon with Metal 4, Python 3.11+, Xcode Command Line Tools (`xcrun metal`), CMake, and Zig 0.17.0 (in `~/.local/bin/zig` or `PATH`).

```bash
git clone https://github.com/cantkow/muse-glimmer-15-30b-exl3-m5-ultra.git
cd muse-glimmer-15-30b-exl3-m5-ultra

# Validate configuration and inspect the resolved serve command
python3 -m mac validate

# Download pinned EXL3 checkpoint + official DFlash-2 drafter, build TensorFold Metal 4, and start on 0.0.0.0:8888
python3 -m mac up

# Check health, memory, and served model capabilities
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain the difference between sliding-window RoPE and full NoPE attention in 3 bullet points."
```

To customize paths, port, context window, or disable drafting (`profile = "reference"`), copy `local.example.toml` to `local.toml` (git-ignored) and edit it:

```bash
cp local.example.toml local.toml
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

All results below are from [`20261219-022446-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-022446-quick/) on **1x Apple M5 Ultra (512 GB unified)**, TensorFold `f2dd68f20`, serving `Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg` + `Muse-Glimmer-1.5-30B-assistant` with `--context 1048576 --parallel 2 --prompt-cache-gib 16 --vision --vision-pdf --temperature 1.0 --top-p 0.95 --top-k 64`.

### EXL3 4.0 bpw (`mcg`) vs Verbatim BF16

| Benchmark | BF16 + DFlash-2 (`65.5 GiB`) | EXL3 4.0 bpw `mcg` + Q6 NAX DFlash-2 (`20.32 GiB`) | Speedup / Delta |
|---|---:|---:|---:|
| **Logic (thinking off, 2 streams)** | 10/10 (18.1 tok/s) | **10/10** (75.9 tok/s avg, up to 123.9 tok/s) | **0 loss · 4.2x faster** |
| **Logic (thinking on, 2 streams)** | 10/10 (15.7 tok/s) | **10/10** (65.2 tok/s avg, up to 100.7 tok/s, 0 leaks) | **0 loss · 4.2x faster** |
| **MMLU-57** (1/subject, seed 2026) | 48/57 (84.2%, 14.3 tok/s) | **48/57 (84.2%, 56.3 tok/s)** | **0 loss · 3.9x faster** |
| **GSM8K-50** | 50/50 (100.0%, 19.6 tok/s) | **49/50 (98.0%, 85.0 tok/s)** | **-1 prob · 4.3x faster** |
| **Vision (6-case)** | 6/6 (36.7 tok/s) | **6/6 (69.5 tok/s)** | **0 loss · 1.89x faster** |
| **Tools (`<atem:function_calls>`)** | 5/5 | **5/5** | **0 loss** |
| **Structured outputs** | 18/18 obey, 12/12 parity | **18/18 obey, 12/12 `drafted == plain`** | **0 loss** |
| **Speculative (4-domain avg)** | 47.6 tok/s (4/4 exact) | **149.2 tok/s (4/4 EXACT)** | **3.13x faster** |
| **Sampling (seeded determinism)** | 9/9 exact | **9/9 exact (repeat + undrafted)** | **100% pass** |
| **Agentic-Hermes (12K -> 22K tok)** | PASS (993.4 tok/s prefill, 28.0s) | **PASS (1,312.5 tok/s prefill, 88.4% cache, 20.0s)** | **1.32x prefill · 1.40x wall** |
| **500-word story (thinking)** | PASS (55.5 tok/s) | **PASS (92.0 tok/s, 500w)** | **1.66x faster** |
| **Chained 4-turn** | 4/4 PASS (41.8 tok/s story) | **4/4 PASS (83.1 tok/s story)** | **1.99x faster** |
| **Ruler c=1 (code / structured)** | 76.0 / 35.6 tok/s | **286.0 / 147.3 tok/s** | **3.76x / 4.14x faster** |
| **Warm TTFT (`Hello there`)** | 2,797 ms | **238 ms** | **11.8x faster** |

### Speculative Decoding Parity (Drafted vs Plain)

| Domain | Drafted (tok/s) | Plain (tok/s) | Speedup | Greedy Parity |
|---|---:|---:|---:|---|
| `prose` | 76.0 | 52.9 | 1.44x | **EXACT** (`e029da8246d4`) |
| `code` | 170.2 | 93.9 | 1.81x | **EXACT** (`503a9d1c37b5`) |
| `structured` | **276.6** | 69.8 | **3.96x** | **EXACT** (`5e476bee896c`) |
| `list` | 73.8 | 37.2 | 1.98x | **EXACT** (`e3b0c44298fc`) |
| **Average** | **149.2** | **63.5** | **2.35x** | **4/4 EXACT** |

### Cold Prefill Throughput (Server Telemetry, Metal 4 NAX FlashAttention)

| Prompt Length | Uncached Tokens | Server TTFT | Effective Prefill |
|---:|---:|---:|---:|
| 4,554 | 4,405 | 3.13 s | **1,455 tok/s** |
| 8,895 | 8,746 | 6.00 s | **1,483 tok/s** |
| 11,986 (`agentic-hermes` turn 1) | 11,986 | 9.13 s | **1,312.5 tok/s** |
| 17,658 | 17,509 | 11.46 s | **1,541 tok/s** |
| 35,121 | 34,972 | 23.46 s | **1,497 tok/s** |

*(Note: Muse Glimmer's `chat_template.jinja` has a fixed 149-token system prompt and begins assistant turns with `to=self` reasoning tokens even at `reasoning_effort="low"`, so `recipe-harness`'s `max_tokens=8` `prefill` probe and 256-token `ruler` prose/list cells record `ttft=null` / empty content identically to BF16; actual server-side cold prefill timings and `agentic-hermes` turn-1 prefill are reported above.)*

## Architecture & Engine Highlights

- **Fused Metal 4 NAX EXL3 Kernels (`mg_exl3.metal`):**
  - Cross-sublayer fused `rot_out + Gemma post-norm + residual add + next Gemma pre-norm + EXL3 rot_in` (eliminating 103 full-GPU barriers and 103 single-core norm dispatches per forward pass), plus fused `sigmoid(gate) * attn + rot_in` and `rot_out(Gate, Up) + SwiGLU + rot_in(Down)` (over 620 barriers eliminated per round).
  - Shared-`suh` fused `QKVG` and `Gate/Up` NAX kernels, 4-way split-K NAX `O`/`Down` kernels, and `deq_f16 + 64x128x256 FP16 NAX GEMM` for wide prefill (`rows >= 64`).
- **Load-Time Metal 4 NAX Q6 DFlash-2 Drafter (`mg_df_q6.metal`):**
  - Quantizes the 5-layer BF16 drafter, `fc`, and drafter copy of `lm_head` on GPU at load (~30 ms; 7.9 GiB → 3.1 GiB), with contiguous K-slicing, fused `QKV` / `Gate+Up`, fused FP16 `conv_prep` / `SwiGLU` / `RMSNorm`, and fused 15-row Q6 NAX `lm_head + softcap + Top-16` (`5.5 ms` draft latency, 3.16x faster than BF16).
- **0-ULP Bit-Exact Speculative Verification:** Metal 4 NAX `16x64` target `lm_head` across all `rows=1..16`, constant split-K FlashDecoding (`16` splits on full layers, `4` on sliding layers), and identical EXL3 NAX K-reduction order guarantee bit-exact parity (`4/4` greedy, `12/12` structured, `9/9` seeded sampling).
- **Metal 4 NAX FlashAttention Prefill (`mg_attn_nax*.metal`):** Native `RT=32` NAX FlashAttention for both full NoPE and sliding-2048 ring layers delivers flat **1,455–1,541 tok/s** cold prefill from 4K to 35K tokens.
- **Multimodal & Native 1M Context:** Verbatim BF16 50-layer ViT-G/14 perception encoder (PNG/JPEG/WebP/video/PDF via pinned codecs & PDFium), 3:1 sliding-2048 RoPE (theta=500K) + full NoPE KV cache, and native `<atem:function_calls>` tool parsing.

## Pinned Artifacts

| Component | Repository / Source | Pinned Revision |
|---|---|---|
| EXL3 4.0 bpw `mcg` Checkpoint | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) | `63e28a23453c87ec1ee9ae75b04b7f555d1c059e` |
| Base Model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| Official DFlash-2 Drafter | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |
| Engine (`TensorFold`) | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3) (`feat/muse-glimmer-metal-exl3`) | `f2dd68f2078829b1cf1c681247ebcd3639567e5a` |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Recipe code is licensed under the **Apache 2.0 License** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Model weights and drafter weights are governed by the upstream Apache 2.0 license and usage policy from Meta.
