# Video Sparse & Quantized Attention Lab (`video-sparse-attn-lab`)

Empirical & analytical testbed for **Problem 12: Hardware-Aligned Spatiotemporal Sparse & Quantized Attention for Video DiTs** (Sections 4.10.1–4.10.2 of `docs/AI Compute Optimization Audit.md`), comparing exact dense **FlashAttention-3**, **Token-Level 3D Sliding Window**, **Sliding Tile Attention (STA)**, **Radial Attention**, **SageAttention2 (INT4/FP8)**, **SpargeAttn (Two-Stage Online Filter)**, and **Hybrid STA/Radial + Dynamic Anchor Blocks**.

## Directory Structure

- `src/video_sim.py` — **Pathway A:** 3D spatiotemporal Video DiT attention stress harness ($T \times H \times W$ latent tokens, head dim $D=64$, persistent DiT channel-wise outliers, raster vs. 3D-tile-contiguous permutations) across 3 regimes:
  1. `smooth_local`: continuous optical flow + 2 drifting foreground objects.
  2. `hard_scene_cuts`: abrupt $A \to B \to A'$ shot/reverse-shot cuts with high-norm scene anchor frames.
  3. `long_range_reentry`: character appears early (top-left, $t \le 1$), exits, and re-enters late (bottom-right, $t \ge T-2$).
- `src/sparse_patterns.py` — **Pathway B:** Exact tiled online-softmax FlashAttention-3, Token-Level 3D Sliding Window (raster & 3D-ordered, measuring wasted masked compute on $64\times 64$ and $128\times 128$ GPU tiles), Sliding Tile Attention (STA), Radial Attention, and asymptotic scaling sweep up to $N = 65{,}536$ ($32 \times 32 \times 64$).
- `src/sage_sparge.py` — **Pathway C:** SageAttention2 (channel-wise $K$/$V$ mean smoothing + per-block symmetric INT4 $QK^\top$ + OCP FP8 E4M3 $PV$) and SpargeAttn (Stage-1 compressed block cosine-similarity + `TopCdf` filter, Stage-2 online softmax-aware $PV$ tile skipping, and short-sequence overhead model).
- `src/hybrid_sta.py` — **Pathway D:** Hybrid STA & Radial Attention augmented with a $2\%\text{--}5\%$ dynamic anchor-block budget, comparing three anchor selectors: `CoarseDot` (mean-pooled), `HighNormSink` (query-blind key-norm), and `DualRep` (mean + max-norm token representative per tile), plus composition with SageAttention2 INT4/FP8.
- `src/metrics.py` — Global relative L2, stress-region relative L2 (`StrL2`), p99 token relative L2, cosine similarity, attention mass recall (`StrRec`), tile density, wasted masked compute %, and Hopper/Ada kernel speedup model.
- `src/run_benchmarks.py` — Reproduces all tables and writes `results/benchmark_results.json` and `results/summary_table.csv`.
- `tests/test_video_sparse_attn.py` — 8 pytest unit tests covering numerical exactness, tile alignment, scaling laws, quantization bounds, smoothing invariance, and hybrid recovery.

## Reproducing Results

```bash
cd video-sparse-attn-lab
python3 -m pytest -v tests/
python3 -m src.run_benchmarks
```

---

## Key Empirical Findings ($N = 4096 = 16 \times 16 \times 16$, $D = 64$, $B = 64$)

### 1. Hardware Tile Alignment: Why Token-Level 3D Windows Waste 62%–80% of GPU Compute

Even when tokens are reordered into 3D-tile-contiguous layout, an unaligned token-level 3D sliding window (`r=(2,4,4)`) activates partial $B \times B$ GPU tiles where the majority of MACs are masked out:

| Method | Tile Size $B$ | Token Density | Active Tile Density | Wasted Masked Compute | Effective FLOP Reduction | `smooth_local` Rel L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Token-3D-Win (Raster) | 64 | 6.78% | 18.07% | **62.46%** | 5.54x | 0.0315 |
| Token-3D-Win (3D-Order) | 64 | 6.78% | 21.48% | **68.43%** | 4.65x | 0.0315 |
| **STA (Tile-Aligned)** | **64** | **21.48%** | **21.48%** | **0.00%** | **4.65x** | **0.0152** |
| Token-3D-Win (Raster) | 128 | 6.78% | 28.91% | **76.54%** | 3.46x | 0.0315 |
| Token-3D-Win (3D-Order) | 128 | 6.78% | 34.38% | **80.27%** | 2.91x | 0.0315 |
| **STA (Tile-Aligned)** | **128** | **34.38%** | **34.38%** | **0.00%** | **2.91x** | **0.0094** |

At the exact same GPU tile cost (`21.48%` at $B=64$, `34.38%` at $B=128$), **STA cuts L2 error by $2.1\times\text{--}3.4\times$** over a token-level 3D window because zero tensor-core MACs are thrown away to masking.

### 2. Cross-Regime Comparison: Smooth Motion vs. Hard Cuts vs. Long-Range Re-Entry

Metrics below report active QK/PV tile density, effective FLOP reduction (including online filter overhead), modeled Hopper/Ada speedup (`H100x`), global relative L2 (`RelL2`), **stress-region relative L2 (`StrL2`)**, and **stress-region attention recall (`StrRec`)**:

| Method | Smooth `RelL2` | Hard Cuts `StrL2` (`StrRec`) | Re-Entry `StrL2` (`StrRec`) | Avg `FLOPx` | Avg `H100x` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| FA-3 Dense (Exact) | 0.0000 | 0.0000 (100%) | 0.0000 (100%) | 1.00x | 1.00x | Baseline |
| Token-3D-Win (Raster, $B=64$) | 0.0315 | 0.7891 (7.1%) | 0.6039 (36.8%) | 5.54x (62.5% waste) | 4.87x | `[NOT PROMISING]` |
| STA ($B=64, r=(1,1,1)$) | **0.0152** | **0.7891 (13.2%)** | **0.6205 (39.8%)** | **4.65x** | 4.19x | `[MIXED]` |
| Radial-Attn ($B=64$) | 0.0260 | 0.0482 (46.9%) | **0.6346 (43.1%)** | 3.07x | 2.89x | `[MIXED]` |
| SageAttn2-NoSmooth (INT4/FP8) | 0.0362 | 0.0321 (100%) | 0.1383 (100%) | 1.00x | 1.97x | `[NOT PROMISING]` |
| **SageAttn2-Smooth (INT4/FP8)** | **0.0068** | **0.0120 (100%)** | **0.0834 (100%)** | 1.00x | **1.97x** | **`[PROMISING]`** |
| SpargeAttn (`cdf=0.85`, INT4/FP8) | 0.0253 | 0.0335 (95.5%) | **0.6347 (42.9%)** | 3.90x | 6.45x | `[MIXED]` (cliff!) |
| **SpargeAttn (`cdf=0.90`, INT4/FP8)** | **0.0146** | **0.0317 (97.1%)** | **0.0768 (98.2%)** | 3.05x | **5.31x** | **`[PROMISING]`** |
| Hybrid-STA+5%-CoarseDot | 0.0104 | 0.0589 (55.6%) | **0.6294 (41.8%)** | 3.82x | 3.52x | `[NOT PROMISING]` |
| Hybrid-STA+5%-HighNormSink | 0.0141 | **0.7888 (13.7%)** | 0.0470 (94.4%) | 3.82x | 3.52x | `[NOT PROMISING]` |
| **Hybrid-STA+5%-DualRep** | **0.0120** | **0.1011 (54.0%)** | **0.0368 (95.5%)** | **3.81x** | 3.52x | **`[PROMISING]`** |
| **Hybrid-STA+5%-DualRep+Sage2** | **0.0130** | **0.1042 (54.0%)** | **0.0791 (95.5%)** | **4.03x** | **6.71x** | **`[PROMISING]`** |
| **Hybrid-Radial+3%-DualRep** | **0.0167** | **0.0448 (81.1%)** | **0.0193 (97.6%)** | 2.79x | 2.65x | **`[PROMISING]`** |

### 3. Why Naive Hybrid Anchor Selectors Fail — and Why `DualRep` Succeeds

A central discovery of Pathway D is a sharp complementarity between mean-pooled scoring and norm-based sink selection:
- **Mean-pooled `CoarseDot` fails on localized re-entry (`StrL2 = 0.6294`):** When a character occupies $\le 50\%$ of a 64-token tile, mean-pooling dilutes the character's semantic vector against surrounding background tokens whose 3D positional features are anti-correlated across distant frames and opposite corners.
- **Query-blind `HighNormSink` fails on hard scene cuts (`StrL2 = 0.7888`):** Global key-norm ranking selects high-energy tiles without matching query-to-key scene identity, missing the reverse-shot anchor.
- **`DualRep` (tile mean + tile max-norm token representative, scored via $\max(\bar{Q}_I \bar{K}_J^\top, Q^{\max}_I (K^{\max}_J)^\top)$)** captures *both* full-frame scene semantics and localized object spikes within the exact same $2\%\text{--}5\%$ tile budget (`StrL2` drops $16.9\times$ on re-entry and $7.8\times$ on hard cuts at `3.81x` FLOP reduction, and `6.43x–7.27x` modeled Hopper speedup when composed with SageAttention2 INT4/FP8).

### 4. Asymptotic Scaling ($B = 128$, up to 65K HunyuanVideo Scale) & Short-Sequence Overhead

- **Temporal scaling ($S=256$, $T: 16 \to 128$):** Both STA ($2.91\times \to 21.56\times$) and Radial Attention ($1.88\times \to 1.98\times$ at small $S=256$ due to $n_s=2$ clamping; $6.54\times$ at $65\text{K}$) reduce FLOPs with video length.
- **Spatial scaling ($T=16$, $S: 1024 \to 2048$):** STA tile density halves (`13.43% -> 7.39%`, linear $O(S)$), while **Radial Attention stays pinned near `25.0% -> 23.2%`**, empirically confirming its **$O(S^2)$ quadratic bottleneck in spatial resolution**. At $65{,}536$ tokens ($32 \times 32 \times 64$), STA achieves **$25.9\times$** FLOP reduction vs. Radial's **$6.54\times$**.
- **SpargeAttn short-sequence overhead ($B=64, D=64$):** Stage-1 pooling + self-similarity + warp `TopCdf` sort + launch overhead consumes **22.66%** of dense FLOPs at $N=512$ and **5.75%** at $N=1024$, eroding FP16 speedup to `1.75x–2.79x`, before becoming negligible (**0.40%** at $N=4096$, **0.02%** at $N=65{,}536$).
