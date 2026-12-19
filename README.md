# Muse-Glimmer-1.5-30B EXL3 (4.0 / 3.5 / 3.0 / 2.5 bpw `mcg`) + DFlash-2 on Apple M5 Ultra

Turnkey local serving recipe for **[`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg)** (default daily driver, **20.32 GiB**), **[`3.5 bpw mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3p5bpw-mcg)** (**18.87 GiB**), **[`3.0 bpw mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg)** (**17.39 GiB**), and **[`2.5 bpw mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-2p5bpw-mcg)** (**15.94 GiB**) — EXL3 `mcg` quantizations of [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) — with Meta's official **DFlash-2 speculative drafter** ([`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), auto-quantized to Metal 4 NAX Q4 + shared Q6 `lm_head` at load), verbatim **BF16 50-layer ViT-G/14 vision + video + PDF**, and **1,048,576-token native context** on **Apple Silicon (Metal 4 NAX)** via [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3).

All four EXL3 checkpoints pass **10/10** logic (thinking off & on), **49/50 (98.0%)** GSM8K-50, **6/6** vision, **18/18** structured (**12/12** parity), **4/4 EXACT** speculative greedy parity, **9/9** seeded sampling parity, and full **Agentic-Hermes** multi-turn tool use in **19.3–20.0s** with **1,336–1,527 tok/s** flat cold prefill (4K–35K tokens).

- **Latest 4.0 bpw Run (Recommended):** [`20261219-043337-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-4bpw-mcg-m5/20261219-043337-quick/) (**177.6 tok/s** spec avg, **344.1** structured, **50/57** MMLU)
- **Latest 3.5 bpw Run:** [`20261219-082937-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-3p5bpw-mcg-m5/20261219-082937-quick/) (**18.87 GiB**, 20.14 dB SNR, **144.1** standalone spec, **92.5** prose, **93.5** logic)
- **Latest 3.0 bpw Run:** [`20261219-044541-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-3bpw-mcg-m5/20261219-044541-quick/) (**173.5 tok/s** spec avg, **229.9** code, **485.1** ruler code)
- **Latest 2.5 bpw Run:** [`20261219-070027-quick`](https://recipes.c21r.com/target/muse-glimmer-15-30b-exl3-2p5bpw-mcg-m5/20261219-070027-quick/) (**15.94 GiB**, **50.5 tok/s** plain / **155.5** standalone spec, **97.3** GSM8K, **88.3** vision, **94.3** logic)
- **Recipe Hub Page:** [`recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/`](https://recipes.c21r.com/recipe/muse-glimmer-15-30b-exl3-m5-ultra/)
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/commit/58491d3f6a67403aea786559ae40fb5ce5db4e3a) (`feat/muse-glimmer-metal-exl3` @ `58491d3f6a67403aea786559ae40fb5ce5db4e3a`)

## At a Glance

| Property | Value |
|---|---|
| Target hardware | Apple M5 Ultra (512 GB unified, macOS); runs on any Metal 4 Apple Silicon Mac with >= 64 GB unified memory (>= 32 GB with 2.5/3.0 bpw or reduced `--context`) |
| Checkpoints | **4.0 bpw (default):** 20.32 GiB (21.45 dB) · **3.5 bpw:** 18.87 GiB (20.14 dB) · **3.0 bpw:** 17.39 GiB (15.62 dB) · **2.5 bpw:** 15.94 GiB (14.29 dB); all preserve verbatim BF16 embeddings, norms, & 50L ViT-G/14 vision tower |
| Speculative drafter | Official 5-layer DFlash-2 (`block_size=16`, taps `[1, 13, 25, 37, 49]`), load-time asymmetric Q4 NAX layers (`1.48 GiB`) + 0-ULP shared Q6 NAX `lm_head` (`1.05 GiB`, `4.9 ms` draft) |
| Default endpoint | `http://0.0.0.0:8888/v1` (OpenAI-compatible `/v1/chat/completions`, API key `apikey`) |
| Context & concurrency | **1,048,576 tokens** native (3:1 sliding-2048 RoPE / full NoPE; ~13 GiB KV/stream), `--parallel 2`, `16 GiB` prefix cache |
| Sampling defaults | Upstream `generation_config.json`: `temperature=1.0`, `top_p=0.95`, `top_k=64` |
| Standalone speed (M5 Ultra) | **4.0:** 45.8 / 133.6 · **3.5:** 46.4 / 144.1 · **3.0:** 47.1 / 118.1 · **2.5:** **50.5 / 155.5 tok/s** (`0/64` mismatches) |
| Cold prefill (4K -> 35K) | **1,412–1,527 tok/s** flat via Metal 4 NAX FlashAttention + swizzled 64x128x256 FP16 NAX GEMM |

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

To use the smaller **3.0 bpw (`17.39 GiB`)** or **2.5 bpw (`15.94 GiB`)** checkpoints, copy `local.example.toml` to `local.toml` (git-ignored) and override `[model]`:

```toml
# EXL3 3.0 bpw mcg (17.39 GiB)
[model]
repo = "BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg"
revision = "470216209f3e3606a9a301ea573059412c0cdc96"

# Or EXL3 2.5 bpw mcg (15.94 GiB — 4.1x smaller than BF16)
# [model]
# repo = "BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-2p5bpw-mcg"
# revision = "92776e23e77545b8fc3aee3f835dfee827090cbf"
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

All results below are on **1x Apple M5 Ultra (512 GB unified)**, serving with `--context 1048576 --parallel 2 --prompt-cache-gib 16 --vision --vision-pdf --drafter Muse-Glimmer-1.5-30B-assistant --temperature 1.0 --top-p 0.95 --top-k 64`.

### BF16 vs EXL3 4.0 / 3.5 / 3.0 / 2.5 bpw (`mcg`)

| Benchmark | BF16 (`65.5 GiB`) | 4.0 bpw (`20.32 GiB`) | 3.5 bpw (`18.87 GiB`) | 3.0 bpw (`17.39 GiB`) | 2.5 bpw (`15.94 GiB`) |
|---|---:|---:|---:|---:|---:|
| **Logic (thinking off, 2 streams)** | 10/10 (18.1) | **10/10** (93.4) | **10/10** (93.5, peak 144.9) | **10/10** (83.2) | **10/10 (94.3)** |
| **Logic (thinking on, 2 streams)** | 10/10 (15.7) | **10/10** (82.5) | **10/10** (78.8) | **10/10** (81.2) | **10/10 (86.5)** |
| **MMLU-57** (1/subject, seed 2026) | 48/57 (84.2%) | **50/57 (87.7%, 59.8)** | 47/57 (82.5%, 61.4) | 47/57 (82.5%, 60.5) | 47/57 (82.5%, **64.5**) |
| **GSM8K-50** | 50/50 (100%) | **49/50 (98.0%, 93.1)** | **49/50 (98.0%, 91.0)** | **49/50 (98.0%, 94.1)** | **49/50 (98.0%, 97.3)** |
| **Vision (6-case)** | 6/6 (36.7) | **6/6 (76.5)** | **6/6 (74.0)** | **6/6 (72.2)** | **6/6 (88.3)** |
| **Structured outputs** | 18/18 (12/12) | **18/18 (12/12)** | **18/18 (12/12)** | **18/18 (12/12)** | **18/18 (12/12)** |
| **Speculative (4-domain avg)** | 47.6 (4/4) | **177.6 (4/4 EXACT)** | **133.4 (4/4 EXACT)** | **173.5 (4/4 EXACT)** | **138.9 (4/4 EXACT)** |
| **Sampling (seeded determinism)** | 9/9 exact | **9/9 exact** | **9/9 exact** | **9/9 exact** | **9/9 exact** |
| **Agentic-Hermes (12K -> 22K)** | PASS (993, 28s) | **PASS (1,343, 19.6s)** | **PASS (1,350, 19.9s)** | **PASS (1,360, 19.3s)** | **PASS (1,393, 20.0s)** |
| **500-word story** | think PASS | think PASS (116.9) | **direct & think PASS** | think PASS (109.0) | **direct & think PASS** |
| **Cold prefill (4K–35K)** | — | 1,412–1,491 | 1,336–1,479 | 1,414–1,520 | **1,435–1,527** |
| **Warm TTFT (`Hello there`)** | 2,797 ms | 271 ms | 270 ms | **164 ms** | 173 ms |

### Speculative Decoding Parity (Drafted vs Plain, 4/4 EXACT across all quants)

| Domain | 4.0 bpw Drafted / Plain | 3.0 bpw Drafted / Plain | 2.5 bpw Drafted / Plain |
|---|---:|---:|---:|
| `prose` | 83.3 / 58.1 (**1.43x**) | 88.3 / 60.2 (**1.47x**) | **90.7** / 65.8 (**1.38x**) |
| `code` | **203.0** / 103.2 (**1.97x**) | **229.9** / 100.2 (**2.29x**) | 155.0 / 68.6 (**2.26x**) |
| `structured` | **344.1** / 77.2 (**4.46x**) | **288.5** / 67.9 (**4.25x**) | 225.3 / 58.1 (**3.88x**) |
| `list` | 79.9 / 41.8 (**1.91x**) | 87.2 / 42.9 (**2.03x**) | 84.8 / 44.1 (**1.92x**) |
| **Average** | **177.6** / 70.1 (**2.53x**) | **173.5** / 67.8 (**2.56x**) | **138.9** / 59.1 (**2.35x**) |

### Cold Prefill Throughput (Server Telemetry, Metal 4 NAX FlashAttention)

| Prompt Length | 4.0 bpw | 3.0 bpw | 2.5 bpw |
|---:|---:|---:|---:|
| ~4.5K (~4.4K new) | 3.12 s (**1,412 tok/s**) | 3.10 s (**1,414 tok/s**) | 3.06 s (**1,435 tok/s**) |
| ~8.9K (~8.7K new) | 5.99 s (**1,454 tok/s**) | 5.82 s (**1,508 tok/s**) | 5.73 s (**1,527 tok/s**) |
| ~12.0K (`agentic-hermes` turn 1) | 8.64 s (**1,388 tok/s**) | 8.54 s (**1,403 tok/s**) | 8.37 s (**1,431 tok/s**) |
| ~17.6K (~17.5K new) | 11.75 s (**1,491 tok/s**) | 11.49 s (**1,520 tok/s**) | 11.48 s (**1,525 tok/s**) |
| ~35.1K (~35.0K new) | 23.57 s (**1,483 tok/s**) | 23.52 s (**1,490 tok/s**) | 23.11 s (**1,513 tok/s**) |

*(Note: Muse Glimmer's `chat_template.jinja` has a fixed 149-token system prompt and begins assistant turns with `to=self` reasoning tokens even at `reasoning_effort="low"`, so `recipe-harness`'s `max_tokens=8` `prefill` probe and 256-token `ruler` prose/list cells record `ttft=null` / empty content identically to BF16; actual server-side cold prefill timings and `agentic-hermes` turn-1 prefill are reported above.)*

## Architecture & Engine Highlights

- **Fused Metal 4 NAX EXL3 Kernels (`mg_exl3.metal`):**
  - Cross-sublayer fused `rot_out + Gemma post-norm + residual add + next Gemma pre-norm + EXL3 rot_in` (eliminating 103 full-GPU barriers and 103 single-core norm dispatches per forward pass), plus fused `sigmoid(gate) * attn + rot_in` and `rot_out(Gate, Up) + SwiGLU + rot_in(Down)` (over 620 barriers eliminated per round).
  - Pure-32-bit `MgExl3Dec<2u>` (2 `uint32` loads/tile) and `MgExl3Dec<3u>` decoders, shared-`suh` fused `QKVG` and `Gate/Up` NAX kernels, `sk1` L2-resident `o_proj` + 4-way split-K NAX `mlp_down`, and `deq_f16 + swizzled 64x128x256 FP16 NAX GEMM` for wide prefill (`rows >= 64`).
- **Load-Time Metal 4 NAX Asymmetric Q4 DFlash-2 Drafter (`mg_df_q4.metal`):**
  - Quantizes the 5-layer BF16 drafter + `fc` to group-64 asymmetric Q4 NAX (`1.48 GiB`) on GPU at load (~30 ms), with contiguous K-slicing, fused `QKV` / `Gate+Up`, fused FP16 `conv_prep` / `SwiGLU` / `RMSNorm`, and fused 15-row Q6 NAX `lm_head + softcap + Top-16` (`4.9 ms` draft latency, 3.6x faster than BF16).
- **0-ULP Shared Q6 NAX Target `lm_head` (`mg_df_q6.metal`):**
  - Target EXL3 verification borrows the drafter's `1.05 GiB` Q6 NAX `lm_head` (zero extra RAM; cuts target `lm_head` bandwidth 2.6x vs BF16) using a 16-row tiled 0-ULP kernel (`mg_q6_nax_lm_head_f32`), combined with constant split-K FlashDecoding (`16` splits full, `4` splits sliding) to guarantee bit-exact parity (`4/4` greedy, `12/12` structured, `9/9` seeded sampling).
- **Metal 4 NAX FlashAttention Prefill (`mg_attn_nax*.metal`):** Native `RT=32` NAX FlashAttention for both full NoPE and sliding-2048 ring layers delivers flat **1,412–1,527 tok/s** cold prefill from 4K to 35K tokens.

## Pinned Artifacts

| Component | Repository / Source | Pinned Revision |
|---|---|---|
| EXL3 4.0 bpw `mcg` (default, 20.32 GiB) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg) | `b2480ded3de77a03ae06a054f95e92229fcba715` |
| EXL3 3.5 bpw `mcg` (18.87 GiB) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3p5bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3p5bpw-mcg) | `213350d063c0a7255f8d30c9fa04dda30dad262a` |
| EXL3 3.0 bpw `mcg` (17.39 GiB) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-3bpw-mcg) | `470216209f3e3606a9a301ea573059412c0cdc96` |
| EXL3 2.5 bpw `mcg` (15.94 GiB) | [`BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-2p5bpw-mcg`](https://huggingface.co/BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-2p5bpw-mcg) | `92776e23e77545b8fc3aee3f835dfee827090cbf` |
| Base Model | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |
| Official DFlash-2 Drafter | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | `f8417c127ef82fd30337acd210ea2a89c9f9f65c` |
| Engine (`TensorFold`) | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/muse-glimmer-metal-exl3) (`feat/muse-glimmer-metal-exl3`) | `58491d3f6a67403aea786559ae40fb5ce5db4e3a` |

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Recipe code is licensed under the **Apache 2.0 License** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Model weights and drafter weights are governed by the upstream Apache 2.0 license and usage policy from Meta.
