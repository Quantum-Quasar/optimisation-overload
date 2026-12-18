# `multimodal-rag-video-indexing`

**Wave 20 — Multimodal Long-Video (10-Hour+) Hierarchical Spatio-Temporal Indexing & Late-Interaction ColPali/MUVERA Retrieval Bounds**

Indexing a 10-hour video ($36{,}000\text{ s}$) at $1\text{–}2\text{ FPS}$ generates $36{,}000\text{–}72{,}000$ frames and $20\text{M–}73.7\text{M}$ ColPali visual patch tokens. Naive per-frame per-patch late-interaction indexing explodes RAM to $37.75\text{–}151.0\text{ GB}$ and $>9{,}400\text{ ms}$ query latency, while coarse single-vector clip pooling or uniform $0.1\text{ FPS}$ subsampling collapses to $<15\%\text{–}24\%$ Recall@10 on brief 2-second OCR/object needles.

This lab designs, mathematically proves (in `PROOFS.md` and pure **Lean 4.36.0 core** `proofs.lean`), and empirically verifies two novel research-grade algorithms alongside four falsified dead ends.

---

## Novel Algorithms

1. **`HierVideo-MUVERA-RaBitQ` (`HierVideoMuveraRaBitQIndex`)** — 3-Tier Hierarchical Spatio-Temporal Index:
   - **Tier 0 (Dual-Channel Event-Boundary Shot Compression):** Combines *Channel A* (macro scene-cut cosine distance $> \tau_{\text{scene}}$) with *Channel B* (micro max-patch temporal surprise $\max_{p \in [P]} \|v_{t,p} - v_{t_{\text{ref}}, p}\|_2 > \tau_{\text{ocr}}$ with cooldown debounce). Achieves $20\times\text{–}36\times$ temporal compression while retaining **100.0%** of 2-second small-region OCR needles.
   - **Tier 1 (Salience-Anchored RaBitQ-Quantized MUVERA FDE in L3-Resident RAM):** Encodes Tier-0 salient patches into a Fixed-Dimensional Encoding ($d_{\text{FDE}} = 2048$) and compresses it with 2-bit orthogonal RaBitQ ($528\text{ B/keyframe} \implies \mathbf{1.90\text{ MB}}$ total Tier-1 RAM for 10 hours!). Eliminates background SimHash bucket dilution (+6.00 to +6.25 pp Recall@10 at tight rerank budget $M=16$).
   - **Tier 2 (Compact INT8 Salient-Patch Exact MaxSim Rerank):** Evaluates exact ColPali MaxSim over the top-$M$ Stage-1 candidates (`4.53 ms` total 10h two-stage latency on a conservative 20 GB/s, 40 GFLOP/s roofline).
2. **`PS-Anchor + CertMaxSim` (`PSAnchorCertMaxSimIndex`)** — Dual-Channel Patch-Surprise Keyframe Anchor paired with affine-calibrated certified upper-bound early-exit MaxSim reranking, achieving **100.00% Recall@10** while trimming Stage-2 exact reranks from $48.0 \to 41.8$ per query.

---

## Headline Quantitative Results

### 10-Hour Video Analytical Scaling (2 FPS = 72,000 frames, $P = 1024$ patches/frame)

| Metric | Raw ColPali ($D=512$ FP32) | Raw ColPali ($D=128$ FP32) | `HierVideo-MUVERA-RaBitQ` (256 sal. INT8) | `HierVideo` (All 1024 INT8) |
| :--- | ---: | ---: | ---: | ---: |
| Total Index RAM | `150.99 GB` | `37.75 GB` (`56.62 GB` +HNSW) | **`119.87 MB`** (Tier-1: `1.90 MB`) | `473.80 MB` |
| Compression Ratio | `1.0x` | `1.0x` | **`314.9x`** (`157.5x` vs FP16, `1259.7x` vs $D=512$) | **`79.7x`** |
| Query Latency (Roofline) | `>9,437 ms` | `9,437.2 ms` | **`4.53 ms`** (Stage-1: `0.46 ms`, Stage-2: `3.57 ms`) | `<15 ms` |

### Empirical Multi-Seed Results (5 seeds $\times$ 40 brief 2s OCR needles in 3,600 frames)

| Pathway | Verdict | Recall@10 | MRR@10 | Needle Capture | Keyframes | Mean Reranked |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `raw_colpali_oracle` | Baseline (Infeasible RAM) | `100.00%` | `1.0000` | `100.0%` | `3600.0` | `3600.0` |
| **`hier_video_muvera_rabitq_2bit`** | **`[PROMISING]`** | **`99.50%`** | **`0.9950`** | **`100.0%`** | **`100.0`** | `48.0` |
| **`ps_anchor_cert_maxsim_4bit`** | **`[PROMISING]`** | **`100.00%`** | **`1.0000`** | **`100.0%`** | **`100.0`** | **`41.8`** |
| `uniform_0.1fps_subsample` | `[NOT PROMISING]` | `24.00%` (`20.5%` 10-seed) | `0.2400` | `24.0%` | `180.0` | `180.0` |
| `single_mean_pool_clip` | `[NOT PROMISING]` | `10.50%` | `0.0405` | `100.0%` | `180.0` | `180.0` |
| `naive_global_frame_diff` | `[NOT PROMISING]` | `13.00%` | `0.1300` | `13.0%` | `175.8` | `175.8` |

---

## Reproduction & Verification Commands

```bash
# 1. Machine-check pure Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean multimodal-rag-video-indexing/proofs.lean

# 2. Run deterministic verification contract (exits 0 on PASS)
python3 multimodal-rag-video-indexing/verify.py

# 3. Run full pytest unit, parity, and falsification suite
pytest -q multimodal-rag-video-indexing/

# 4. Run full multi-seed benchmark table
python3 multimodal-rag-video-indexing/benchmark.py
```
