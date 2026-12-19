# Muse-Glimmer-1.5-30B EXL3 4.0 bpw (`mcg`) + DFlash-2 on Apple M5 Ultra

Turnkey local serving recipe for **[`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg)** (EXL3 4.0 bpw `mcg` quantization of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)) with Meta's official **DFlash-2 speculative drafter** ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)), verbatim **BF16 50-layer ViT-G/14 vision + video + PDF**, and **1,048,576-token native context** on **Apple Silicon (Metal 4 NAX)** via [`BobClawblaw/TensorFold`](https://github.com/BobClawblaw/TensorFold/tree/feat/muse-glimmer-metal-exl3).

At **20.32 GiB** on disk (3.2x smaller than the 65.5 GiB BF16 checkpoint), this recipe delivers **102.7 tok/s** average speculative throughput across 4 domains (**119.3 tok/s** code, **184.8 tok/s** structured, **4/4 EXACT** 0-ULP greedy parity), **761.6 tok/s** cold agentic prefill, **10/10** logic (both thinking off and on), **49/57 (86.0%)** MMLU-57, **49/50 (98.0%)** GSM8K-50, **6/6** vision, and **5/5** `<atem:function_calls>` tool calling.

- **Latest Verified Qualification Run:** [`20261219-013333-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-013333-quick/)
- **Recipe Hub Page:** [`recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/`](https://recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/)
- **Hugging Face Checkpoint:** [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) (`b129d01d772ef8c8a0d964e4c457ea7d75a9e9f2`)
- **Official DFlash-2 Drafter:** [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`f8417c127ef82fd30337acd210ea2a89c9f9f65c`)
- **Engine:** [`BobClawblaw/TensorFold`](https://github.com/BobClawblaw/TensorFold/commit/2ccf7c4e448bf8b479401c314ffad745d84d1266) (`feat/muse-glimmer-metal-exl3` @ `2ccf7c4e448bf8b479401c314ffad745d84d1266`)

## At a Glance

| Property | Value |
|---|---|
| Target hardware | Apple M5 Ultra (512 GB unified, macOS); runs on any Metal 4 Apple Silicon Mac with >= 64 GB unified memory (>= 32 GB with reduced `--context`) |
| Checkpoint size | **20.32 GiB** (6 safetensors shards; 416 EXL3 4.0 bpw `mcg` matrices @ **21.45 dB** mean SNR + verbatim BF16 embeddings, `lm_head`, norms, and 50L ViT-G/14 vision tower) |
| Speculative drafter | Official 5-layer BF16 DFlash-2 (`block_size=16`, taps `[1, 13, 25, 37, 49]`, **0-ULP bit-exact** greedy & seeded parity) |
| Default endpoint | `http://0.0.0.0:8888/v1` (OpenAI-compatible `/v1/chat/completions`, API key `apikey`) |
| Context & concurrency | **1,048,576 tokens** native (3:1 sliding-2048 RoPE / full NoPE; ~13 GiB KV/stream), `--parallel 2`, `16 GiB` prefix cache |
| Sampling defaults | Upstream `generation_config.json`: `temperature=1.0`, `top_p=0.95`, `top_k=64` |
| Standalone speed | **40.3 tok/s** plain · **84.2 tok/s** with DFlash-2 (**0/64** mismatches) |
| Served speed (speculative) | **102.7 tok/s** 4-domain avg (**119.3** code · **184.8** structured · **4/4 EXACT** parity) |
| Agentic Hermes (12K -> 22K) | **PASS** — **761.6 tok/s** cold turn-1 prefill, **88.4%** warm cache, **38.3s** total |
| Qualification scores | Logic **10/10** off & **10/10** on · MMLU-57 **49/57 (86.0%)** · GSM8K-50 **49/50 (98.0%)** · Vision **6/6** · Tools **5/5** · Structured **18/18 (12/12 parity)** |

## Quickstart

Requirements: macOS on Apple Silicon with Metal 4, Python 3.11+, Xcode Command Line Tools (`xcrun metal`), CMake, and Zig 0.17.0 (in `~/.local/bin/zig` or `PATH`).

```bash
git clone https://github.com/BobClawblaw/muse-glimmer-15-30b-exl3-m5-ultra.git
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

All results below are from [`20261219-013333-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-013333-quick/) on **1x Apple M5 Ultra (512 GB unified)**, TensorFold `2ccf7c4e4`, serving `Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg` + `Muse-Glimmer-1.5-30B-assistant` with `--context 1048576 --parallel 2 --prompt-cache-gib 16 --vision --vision-pdf --temperature 1.0 --top-p 0.95 --top-k 64`.

### EXL3 4.0 bpw (`mcg`) vs Verbatim BF16

| Benchmark | BF16 + DFlash-2 (`65.5 GiB`) | EXL3 4.0 bpw `mcg` + DFlash-2 (`20.32 GiB`) | Speedup / Delta |
|---|---:|---:|---:|
| **Logic (thinking off)** | 10/10 (18.1 tok/s) | **10/10** (45.2 tok/s avg) | **0 loss · 2.5x faster** |
| **Logic (thinking on)** | 10/10 (15.7 tok/s) | **10/10** (36.8 tok/s avg, 0 leaks) | **0 loss · 2.3x faster** |
| **MMLU-57** (1/subject, seed 2026) | 48/57 (84.2%, 14.3 tok/s) | **49/57 (86.0%, 28.4 tok/s)** | **+1.8% · 2.0x faster** |
| **GSM8K-50** | 50/50 (100.0%, 19.6 tok/s) | **49/50 (98.0%, 45.4 tok/s)** | **-1 prob · 2.3x faster** |
| **Vision (6-case)** | 6/6 (36.7 tok/s) | **6/6 (53.5 tok/s)** | **0 loss · 1.46x faster** |
| **Tools (`<atem:function_calls>`)** | 5/5 | **5/5** | **0 loss** |
| **Structured outputs** | 18/18 obey, 12/12 parity | **18/18 obey, 12/12 `drafted == plain`** | **0 loss** |
| **Speculative (4-domain avg)** | 43.0 tok/s (4/4 exact) | **102.7 tok/s (4/4 EXACT)** | **2.39x faster** |
| **Sampling (seeded determinism)** | — | **9/9 exact (repeat + undrafted)** | **100% pass** |
| **Agentic-Hermes (12K -> 22K tok)** | PASS (442.3 tok/s prefill, 64.2s) | **PASS (761.6 tok/s prefill, 88.4% cache, 38.3s)** | **1.72x prefill · 1.68x wall** |
| **500-word story (thinking)** | PASS (43.9 tok/s) | **PASS (79.2 tok/s, 500w)** | **1.80x faster** |
| **Chained 4-turn** | 3/4 | **4/4 PASS (46.6–64.4 tok/s)** | **100% pass** |
| **Ruler c=1 (code / structured)** | 76.0 / 35.6 tok/s | **186.6 / 119.7 tok/s** | **2.46x / 3.36x faster** |
| **Warm TTFT (`Hello there`)** | 2,797 ms | **332 ms** | **8.4x faster** |

### Speculative Decoding Parity (Drafted vs Plain)

| Domain | Drafted (tok/s) | Plain (tok/s) | Speedup | Greedy Parity |
|---|---:|---:|---:|---|
| `prose` | 52.4 | 50.7 | 1.03x | **EXACT** (`e029da8246d4`) |
| `code` | 119.3 | 90.2 | 1.32x | **EXACT** (`503a9d1c37b5`) |
| `structured` | **184.8** | 67.4 | **2.74x** | **EXACT** (`8aa912d052a4`) |
| `list` | 54.3 | 35.7 | 1.52x | **EXACT** (`e3b0c44298fc`) |
| **Average** | **102.7** | **61.0** | **1.68x** | **4/4 EXACT** |

### Cold Prefill Throughput (Server Telemetry)

| Prompt Length | Uncached Tokens | Server TTFT | Effective Prefill |
|---:|---:|---:|---:|
| 4,566 | 4,417 | 4.61 s | **990 tok/s** |
| 8,877 | 8,728 | 9.86 s | **900 tok/s** |
| 12,002 (`agentic-hermes` turn 1) | 12,002 | 15.76 s | **761.6 tok/s** |
| 17,574 | 17,425 | 23.65 s | **743 tok/s** |
| 35,133 | 34,984 | 63.66 s | **552 tok/s** |

*(Note: Muse Glimmer's `chat_template.jinja` has a fixed 149-token system prompt and begins assistant turns with `to=self` reasoning tokens even at `reasoning_effort="low"`, so `recipe-harness`'s `max_tokens=8` `prefill` probe and 256-token `ruler` prose/list cells record `ttft=null` / empty content identically to BF16; actual server-side cold prefill timings and `agentic-hermes` turn-1 prefill are reported above.)*

## Architecture & Engine Highlights

- **Fused Metal 4 NAX EXL3 Kernels (`mg_exl3.metal`):**
  - Single-rotation fused `Gemma RMSNorm + EXL3 rot_in`, `sigmoid(gate) * attn + rot_in`, `rot_out(Gate, Up) + SwiGLU + rot_in(Down)`, and `rot_out + Gemma post-norm + residual add` (eliminating 520 GPU barriers per forward round).
  - Shared-`suh` fused `QKVG` and `Gate/Up` NAX kernels, 4-way split-K NAX `O`/`Down` kernels, and `deq_f16 + 64x128x256 FP16 NAX GEMM` for wide prefill (`rows >= 64`).
- **0-ULP Bit-Exact Speculative Verification:** Constant split-K FlashDecoding (`16` splits on full layers, `4` on sliding layers), `tree_gemv` for 1..16-row BF16 `lm_head`, and identical EXL3 NAX K-reduction order across `rows=1..16` guarantee bit-exact parity between drafted and plain decoding (`4/4` greedy, `12/12` structured, `9/9` seeded sampling).
- **Multimodal & Native 1M Context:** Verbatim BF16 50-layer ViT-G/14 perception encoder (PNG/JPEG/WebP/video/PDF via pinned codecs & PDFium), 3:1 sliding-2048 RoPE (theta=500K) + full NoPE KV cache, and native `<atem:function_calls>` tool parsing.

## Pinned Artifacts

| Component | Repository / Source | Pinned Revision |
|---|---|---|
| EXL3 4.0 bpw `mcg` Checkpoint | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) | `b129d01d772ef8c8a0d964e4c457ea7d75a9e9f2` |
| Base Model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| Official DFlash-2 Drafter | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |
| Engine (`TensorFold`) | [`BobClawblaw/TensorFold`](https://github.com/BobClawblaw/TensorFold/tree/feat/muse-glimmer-metal-exl3) (`feat/muse-glimmer-metal-exl3`) | `2ccf7c4e448bf8b479401c314ffad745d84d1266` |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Recipe code is licensed under the **Apache 2.0 License** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Model weights and drafter weights are governed by the upstream Apache 2.0 license and usage policy from Meta.
