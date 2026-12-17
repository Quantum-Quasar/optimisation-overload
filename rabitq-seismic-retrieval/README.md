# `rabitq-seismic-retrieval`: Next-Gen Vector, Learned Sparse & Multi-Vector Retrieval Lab

Empirical algorithmic and systems study covering Audit **Sections 4.9.1–4.9.4**:
1. **RaBitQ & Extended Multi-Bit RaBitQ** (`rabitq.py`) vs. **IVF-PQ (4-bit / 8-bit)** & **Unrotated 1-Bit BQ** (`baselines_dense.py`).
2. **Matryoshka Representation Learning (MRL)** prefix truncation + full-dim binary/FP32 rescoring (`baselines_dense.py`).
3. **Seismic** clustered-summary inverted index vs. **Exact WAND** and **Sparse Brute-Force** on Zipfian SPLADE-like vectors (`seismic.py`).
4. **MUVERA** Fixed-Dimensional Encodings (SimHash partitioning + empty-bucket fill + exact MaxSim rerank) vs. **Exact ColBERT MaxSim** (`muvera.py`).

## Quick Reproduction

```bash
# 1. Run deterministic verification & parity test suite (~17s, 6/6 PASS)
pytest -v rabitq-seismic-retrieval/test_verification.py

# 2. Run full end-to-end benchmark across all 4 workloads (outputs structured JSON)
python3 rabitq-seismic-retrieval/benchmark.py
```

## Key Verified Results
- **RaBitQ Unbiasedness & Certified Bounds (500K pairs, $D=768$ anisotropic):** Mean signed bias $\le 1.85 \times 10^{-5}$; RMSE drops **$7.14\times$** from 1-bit (`0.00933`) to 4-bit (`0.00131`); empirical violation rates sit strictly inside Lévy's theoretical upper bound $2\exp(-c_0^2/2)$ across $c_0 \in \{1.9, 3.0, 4.0\}$ (e.g., `0.0032%–0.0060%` vs `0.0671%` at $c_0=4.0$).
- **RaBitQ vs. IVF-PQ & Unrotated BQ:** At matched ~100 B/doc, 1-bit RaBitQ achieves **0.690** Recall@10 vs. IVF-PQ8's **0.263** and Unrotated BQ's **0.207** (`82.35%` sign collision). 4-bit MSB-first RaBitQ reaches **0.936** Recall@10 at **402 B/doc** (`7.64×` compression) **without touching raw FP32 vectors**; 1-bit FastScan + FP32 rerank@100 hits **1.000**.
- **MRL First-Stage Recall Ceiling:** Naive `d=128` truncation collapses to **0.030** Recall@10 on tail queries; even exact FP32 rescoring on top-150 caps at **0.441** because missed tail candidates cannot be recovered without widening the shortlist (`r=500 -> 1.000`).
- **Seismic vs. WAND:** Exact WAND achieves **100.0%** parity (`0` mismatches, `219.4` docs scored/query). Balanced Seismic (`L=600, alpha=0.45`) hits **0.999** head / **0.980** tail Recall@10 while skipping **70.4%** of blocks (`138.9` docs scored), at **4.49×** RAM overhead (`2,890.9` vs `644.0` B/doc). Over-pruned Seismic (`L=40, alpha=0.10`) collapses to **0.406** head / **0.576** tail Recall@10.
- **MUVERA vs. Exact MaxSim:** `d_FDE=1024` + MaxSim rerank@50 achieves **0.955** Recall@10 (**1.000** at rerank@100) with **5.69× p50 speedup** (`4.98 ms` vs `28.34 ms`, **6.01× QPS**). Low-dim `d_FDE=32` collapses (`r=0.342`, Recall@10 = **0.190** no rerank / **0.538** rerank@50).

## File Structure
- `workloads.py` — Deterministic generators for anisotropic dense ($D=768$), MRL head/tail, Zipfian SPLADE-like sparse, and ColBERT multi-vector workloads.
- `rabitq.py` — 1-bit & Extended Multi-Bit RaBitQ, Dense Haar vs. $O(D \log D)$ Hadamard rotation, 4-bit FastScan LUT, MSB-first progressive refinement, and bound auditor.
- `baselines_dense.py` — IVF-PQ (4-bit/8-bit), Unrotated 1-bit BQ (raw & centered), and MRL prefix + binary/FP32 rescoring.
- `seismic.py` — Seismic (static pruning + geometric clustering + $\alpha$-mass summaries + dynamic `heap_factor` skipping), exact WAND, and CSR brute-force.
- `muvera.py` — MUVERA FDE encoder/searcher and exact ColBERT Chamfer/MaxSim baseline.
- `benchmark.py` — Full end-to-end benchmark runner.
- `test_verification.py` — Deterministic pytest verification & parity test suite.
- `claim.json` — Machine-readable verification contract.
