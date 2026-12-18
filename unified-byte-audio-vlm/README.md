# `unified-byte-audio-vlm` — Wave 16 Frontier #10 (`BLT × Mimi × ST-Submod-VLM`)

Unifies **Byte-Latent Tokenizer-Free patching (`BLT-Guarded`)**, **12.5 Hz Split Semantic-Acoustic Duplex Audio (`Mimi`)**, and **Reversible Spatio-Temporal Submodular Visual Pruning (`ST-Submod-VLM + Rev-Delta-Paging`)** inside a single shared 7B-class GQA BF16 causal streaming backbone.

## Problem Statement

Prior labs (`byte-latent-tokenizer-lab/`, `speech-codec-streaming-lab/`, `vlm-token-pruning-lab/`) solved text byte patching, 12.5 Hz duplex audio RVQ, and reversible visual token pruning independently. Combining all three into a single dynamic-compute causal backbone creates four destructive cross-modal collisions:
1. **Modality Compute Starvation:** Uniform global token budgets let 576-patch visual frames or 50 Hz audio crowd out high-entropy code bytes and transient OCR patches.
2. **Causal Streaming Jitter Collisions:** Unguarded global-entropy BLT patching collapses to `~1.1–1.5 B/patch` on base64/hex/JSON bursts, emitting `100+` tokens in a single `80 ms` tick and breaking the `<200 ms` duplex audio SLA.
3. **50 Hz Unsplit Audio RVQ Dominance:** Flattened `50 Hz × 8` audio (`400 tok/s = 32 tok/tick`) consumes `32×` more temporal backbone tokens than Mimi `12.5 Hz` (`1 tok/tick`), saturating backbone FLOPs and KV growth.
4. **Irreversible Visual Dropping & Non-Causal Lookahead:** Irreversible pruning destroys Turn-2 multi-turn screen-share queries (`0.0%` recall), while non-causal batch-pooled fusion injects `320 ms` of algorithmic lookahead (`p95 ~495 ms`).

## Novel Algorithms

1. **`OmniPatch-Router` (`algorithms.py`)**: Strictly causal, `80 ms`-tick-synchronized 3-tier modality compute allocator enforcing $k_a + k_t + k_v \le B_{\text{tick}} = 40$:
   - **Tier 0 (Hard Real-Time Duplex Audio Floor):** Unconditionally reserves $k_a = 1$ Mimi `12.5 Hz` temporal semantic token + `180M` Depth-Transformer acoustic step (`~4.0 ms`).
   - **Tier 1 (Guarded Monotonic BLT Patcher with Jitter Cap):** Enforces minimum patch stride $P_{\min} \ge 3$ bytes and per-tick cap $k_t^{\max} = 12$ with lossless backpressure pacing across ticks.
   - **Tier 2 (Causal `ST-Submod-VLM` with OCR Protection Floor):** Pins `100%` of high-surprise transient OCR patches first, then fills remaining visual budget (`R = 5%`, `29` tokens/frame) via greedy Nyström submodular facility location.
2. **`Causal-CrossModal-Paging` (`algorithms.py`)**: Partitioned HBM KV budgeter (`2,048` active tokens = `256.0 MiB` hard cap) with protected modality floors (`256` audio / `512` text / `512` visual) and GOP-16 INT8 `Rev-Delta-Paging` host DRAM offload (`509×–525×` empirical, `≥576×` proven per GOP vs. full 32-layer KV offload) enabling `0.75 ms` PCIe Gen5 Turn-2 screen-share rehydration.

## Headline Benchmark Results (Seed `2026`, H100-SXM5 7B GQA Roofline)

### Workload 1: Mixed Voice + Live Code + Screen-Share OCR (`10s`, 125 ticks)
| Method | TFLOP/s | KV (MiB/min) | Duplex p95 (ms) | `<200ms` SLA | Turn-1 OCR | Turn-2 BG | Byte bpb | Max Tok/Tick |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **`OmniPatch-Router` + `Causal-CrossModal-Paging`** | **2.071** | **1,035.8** | **174.6** | **PASS** | **100.0%** | **100.0%** | **0.840** | **38** |
| `Static-BPE-FixedViT-50Hz` (Baseline) | 16.429 | 8,801.2 | 562.9 | FAIL | 100.0% | 100.0% | 0.940 | 620 |
| `Unguarded-Global-Pruning` (Dead End) | 1.555 | 759.0 | 173.6 | PASS | 10.0% | 0.0% | 1.448 | 30 |
| `Unguarded-BLT-Duplex` (Dead End) | 2.601 | 1,319.2 | 175.8 | PASS | 100.0% | 100.0% | 0.840 | 38 |
| `NonCausal-Batch-Pooled` (Dead End) | 2.071 | 1,035.8 | 494.6 | FAIL | 100.0% | 100.0% | 0.840 | 38 |
| `Irreversible-Visual-Drop` (Dead End) | 2.071 | 1,035.8 | 174.6 | PASS | 100.0% | 0.0% | 0.840 | 38 |

### Workload 2: Adversarial High-Entropy Burst + Voice + OCR (`10s`, 125 ticks)
| Method | TFLOP/s | KV (MiB/min) | Duplex p95 (ms) | `<200ms` SLA | Turn-1 OCR | Turn-2 BG | Byte bpb | `P_avg` (B) | Max Tok/Tick |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`OmniPatch-Router` + `Causal-CrossModal-Paging`** | **2.136** | **1,058.2** | **175.3** | **PASS** | **100.0%** | **100.0%** | **0.840** | **5.59** | **40** |
| `Static-BPE-FixedViT-50Hz` (Baseline) | 17.653 | 9,456.8 | 610.5 | FAIL | 100.0% | 100.0% | 0.940 | 2.38 | 654 |
| `Unguarded-Global-Pruning` (Dead End) | 1.581 | 760.5 | 173.5 | PASS | 10.0% | 0.0% | 1.520 | 5.59 | 30 |
| `Unguarded-BLT-Duplex` (Dead End) | 5.859 | 3,052.5 | **211.5** | **FAIL** | 100.0% | 100.0% | 0.870 | **1.49** | **121** |
| `NonCausal-Batch-Pooled` (Dead End) | 2.136 | 1,058.2 | 495.3 | FAIL | 100.0% | 100.0% | 0.840 | 5.59 | 41 |
| `Irreversible-Visual-Drop` (Dead End) | 2.136 | 1,058.2 | 175.3 | PASS | 100.0% | 0.0% | 0.840 | 5.59 | 41 |

### Workload 3: Long Multi-Turn Screen-Share Session (`20s`, 250 ticks, 20 frames)
- **`OmniPatch-Router` + `Causal-CrossModal-Paging`**: `2.143 TFLOP/s` (**7.54×** vs `16.152`), `1,067.6 MiB/min` KV (**8.10×** vs `8,652.8`), peak HBM strictly capped at **`256.0 MiB`** (**11.27×** vs `2,884.25 MiB` static), host DRAM `2.97 MiB` (**509.2×** smaller than full visual KV), duplex p95 **`174.0 ms`** (`0.0%` SLA violations), `100.0%` Turn-1 OCR, `100.0%` Turn-2 BG (`0.751 ms` rehydration).

## Reproduction Commands

```bash
/usr/bin/lean unified-byte-audio-vlm/proofs.lean
python3 unified-byte-audio-vlm/verify.py
pytest -q unified-byte-audio-vlm/
```
