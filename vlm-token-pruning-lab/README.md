# VLM Visual Token Pruning Lab (`vlm-token-pruning-lab/`)

Algorithmic, systems, and formally verified benchmark studying Vision-Language Model (VLM) visual token compression across:
- **Loop 1 (Single-Image Stress):** Dense OCR / Chart-Value Needles, Multi-Turn Background VQA, and Natural-Image Salient VQA across $24\times 24$ ($576$ patches) and $48\times 48$ ($2{,}304$ patches) ViT grids ($R \in \{10\%, 25\%, 50\%, 75\%\}$).
- **Loop 2 (Multi-Frame Video & Multi-Page Document Scaling):** $T \in \{16, 32, 64\}$ frames $\times 24\times 24$ ($9{,}216\text{--}36{,}864$ visual tokens) with static backgrounds, persistent static UI/HUD icons, **1-frame transient OCR events**, **fast camera pans**, and **multi-turn cross-frame spatial-temporal queries** at aggressive $90\%\text{--}95\%$ pruning ($R \in \{5\%, 10\%\}$).

---

## Quick Reproduction & Formal Verification
```bash
# Canonical verification gate (Loop 1 + Loop 2 + Lean 4 formal proofs, <5s on CPU, exits 0)
python3 vlm-token-pruning-lab/verify.py

# Full unit & falsification test suite (28 deterministic tests: 14 Loop-1 + 14 Loop-2)
pytest vlm-token-pruning-lab/ -v

# Standalone Lean 4 core formal proof check (0 sorry, 0 custom axioms)
lean vlm-token-pruning-lab/proofs.lean

# Full deterministic sweeps
cd vlm-token-pruning-lab
python3 -m src.benchmark         # Loop-1 sweep -> results/benchmark_results.json
python3 -m src.video_benchmark   # Loop-2 sweep -> results/loop2_video_results.json
```

---

## Loop-2 Novel Research-Grade Algorithms & Key Results ($T=64$, $36{,}864$ tokens, $R=5\%$)

1. **`ST-Submod-VLM` (Novel Method 1 — Spatio-Temporal Submodular Diversity + Information-Theoretic Surprise):**
   Combines Loop-1's $5\times 5$ Window-Novelty HF score with symmetric von Mises-Fisher temporal residual surprise $\Delta_t^{\text{sym}}(r,c) = \min(1 - \cos(x_t, x_{t-1}), 1 - \cos(x_t, x_{t+1}))$ inside a block-local + Nyström landmark ($W_t=4, m=160$) lazy-greedy (CELF) facility-location + surprise objective. Proven $(1 - 1/e) \approx 0.6321$ coverage guarantee (exact monotonicity & submodularity machine-checked in `proofs.lean`; empirical online dual ratio **`0.987–0.989`**). Retains **`100.0%`** of 1-frame transient OCR events at **`95%`** pruning while slashing exact $O(N^2)$ similarity memory by **`3,686×`** (`1.41 MB` vs `5,184 MB`).
2. **`Rev-Delta-Paging` (Novel Method 2 — Hierarchical Reversible ViT-Delta Paging):**
   Stores GOP keyframes ($G=16$) + sparse active temporal-delta patches ($\|x_{t,p} - x_{k_t,p}\|_2 > \tau_\delta$) in host DRAM (FP16 exact delta or INT8 symmetric quantized delta) and reconstructs only query-relevant frame intervals on Turn 2. Cuts host DRAM by **`9.71×`** (INT8: `7.41 MB` vs `72.0 MB`) and **`6.98×`** (FP16: `10.31 MB` vs `72.0 MB`) over Loop-1 raw per-frame ViT offload — **`621.6×`** less than full 32-layer LLM KV offload (`4,608 MB`) — with `0.029%` GPU routing-key HBM overhead, `2.64 ms` Turn-2 rehydration, and `0.9983` mean frame cosine fidelity.

### Multi-Frame Video Stress (`video_transient_ocr`, $T=64$, $N=36{,}864$ tokens, $R=5\%$, 3-seed mean)
| Method | LLM FLOPs Cut | Prefill Speedup | HBM KV Cut | T1 Transient OCR | T2 Cross-Frame BG | Host DRAM | Submod Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `video_full` ($100\%$) | 0.0% | 1.0× | 0.0% | 100.0% | 100.0% | 0.00 MB | — |
| `uniform_temporal_subsample` *(dead end 1)* | 97.1% | 34.4× | 95.0% | **0.0%** | 0.0% | 0.00 MB | — |
| `naive_temporal_merge` *(dead end 2)* | 97.1% | 34.4× | 95.0% | 100.0% | 100.0% | 0.00 MB | — *(4.20-patch pan blur)* |
| `loop1_frame_independent_hf_sieve` | 97.1% | 34.4× | 95.0% | 25.0% | 0.0% | 68.40 MB | — |
| `st_submod_vlm` *(novel 1)* | 97.1% | 34.4× | 95.0% | **100.0%** | 0.0% | 0.00 MB | **0.987** |
| `rev_delta_paging` *(novel 2)* | 97.1% | 34.4× | 95.0% | 0.0% | **100.0%** | **7.41 MB** | — |
| **`st_submod_rev_delta`** *(Loop-2 combined)* | **97.1%** | **34.4×** | **95.0%** | **100.0%** | **100.0%** | **7.41 MB** | **0.987** |

### Loop-2 Adversarial Falsifications
- **Uniform Temporal Subsampling (`uniform_temporal_subsample`):** `0.0%` transient OCR survival on non-sampled frames ($t^* \not\equiv 0 \pmod{4}$) across $T \in \{16, 32, 64\}$ and 32-page document streams.
- **Naive Cross-Frame Temporal Merging (`naive_temporal_merge`):** `4.20–4.22` patches mean spatial coordinate blur on `video_fast_pan` ($\Delta c = 2$ patches/frame) vs `0.00` patches for `ST-Submod-VLM`.
- **Exact $O(N^2)$ Global Submodular Matrix (`exact_submod_n2`):** `5,184.0 MB` FP32 memory & `2,783.1 GFLOPs` at $N=36{,}864$ vs `1.41 MB` (`3,686×` less) & `12.08 GFLOPs` (`230×` less) for block-local Nyström `ST-Submod-VLM`.

---

## Loop-1 Verified Results ($48\times 48 = 2{,}304$ patches, 5-seed mean, $R=10\%$)
| Method | LLM FLOPs Cut | HBM KV Cut | Turn-1 OCR Surv | Turn-2 BG Surv | Turn-2 Rel L2 | Turn-2 Rehyd |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full` ($100\%$) | 0.0% | 0.0% | 100.0% | 100.0% | 0.000 | 0.00 ms |
| `fastv` ($K=2$) | 82.5% | 84.4% | 0.0% | 0.0% | 1.860 | 0.00 ms |
| `visionzip` | 88.1% | 90.0% | 1.0% | 0.0% | 0.372 | 0.00 ms |
| `sieve` (irrev.) | 88.1% | 90.0% | 0.0% | 0.0% | 1.873 | 0.00 ms |
| `tome` | 88.1% | 90.0% | 45.0% | 100.0% | 0.011 | 0.00 ms |
| `naive_laplacian_hf_sieve` | 88.1% | 90.0% | 0.0% | 100.0% | 1.159 | 0.00 ms |
| `hf_anchor_sieve` | 88.1% | 90.0% | **100.0%** | 100.0% | 1.167 | 0.00 ms |
| `reversible_kv_vit_reprefill` | 88.1% | 89.8% | 0.0% | **100.0%** | 0.928 | 5.25 ms |
| **`hf_reversible_hybrid`** | **88.1%** | **89.8%** | **100.0%** | **100.0%** | **0.877** | **5.25 ms** |

---

## Repository Layout
- `verify.py`: Canonical verification entrypoint (Loop 1 + Loop 2 + Lean 4 formal check).
- `PROOFS.md`: Formal mathematical proofs (Theorems 1–3 & Proposition 4).
- `proofs.lean`: Machine-checked Lean 4 core formalizations (`0 sorry`, `0` custom axioms).
- `claim.json`: Canonical v1 verification contract.
- `src/workloads.py`, `src/cost_model.py`, `src/methods.py`, `src/benchmark.py`: Loop-1 single-image suite.
- `src/video_workloads.py`, `src/video_cost_model.py`, `src/video_methods.py`, `src/video_benchmark.py`: Loop-2 multi-frame video & multi-page suite.
- `tests/test_vlm_pruning.py` (14 tests) & `tests/test_loop2_video.py` (14 tests): Full deterministic pytest suite.
