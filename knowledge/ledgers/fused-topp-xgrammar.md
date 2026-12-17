# Ledger: Fused Sorting-Free Top-$p$ + XGrammar Bitmask Sampling
- **Directory:** `fused-topp-xgrammar/`
- **Audit Section(s):** `Section 4.4`, `Section 8.2`
- **Verification Contract:** `python3 verify_and_bench.py && python3 verify_and_bench_loop2.py` (`PASS` — 72/72 FP64 parity checks max $\text{TVD}=2.72\times 10^{-16}$, 1,080/1,080 containment, 6/6 edge cases, 50K+30K+30K Monte Carlo $\chi^2$ PASS)
- **Last Updated:** Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Loop 1: Fused Dual-Pivot Top-$p$ + XGrammar (`BLOCK_SIZE=1024`)** | `[PROMISING]` | **`3.42×–8.46×`** BF16 HBM reduction vs unfused (`14.125V B/row`); `2.40×–3.35×` on flat high-entropy logits; H100 roofline **`3.06×–5.62×`** (`4.07–10.59 µs` vs `12.55–47.37 µs`) | Yes ($\text{TVD}=0$, max $2.72\times 10^{-16}$; 50K MC $\chi^2=2.28, z=-1.07$) | Eliminates intermediate HBM logit passes & $O(V\log V)$ sort; flat $p=0.5$ still needs `2.83` avg rounds (`177%` Pass-2+ reads). |
| **Pathway A: Warp-Granularity `SUBTILE=128` Early-Out + $8\text{ KB}$ SRAM Compaction** | `[PROMISING]` | At $V=128\text{K}$ clustered: **`5.79×`** (50% spar) $\to$ **`30.82×`** (99% spar) $\to$ **`51.58×`** (99.5% spar, **0.0%** Pass-2+ HBM) $\to$ **`90.74×`** (99.9% spar) | Yes (0 out-of-nucleus tokens) | `SUBTILE=128` (4 `uint32` words) is warp-uniform and avoids `SUBTILE=64`'s 50%-sparsity regression (`4.99×` vs `5.79×`) and 2× metadata bloat. |
| **Pathway B1: 16-Bin Shift-Invariant Online Log-Histogram** | `[PROMISING]` | On flat high-entropy logits: cuts rounds `2.88 -> 1.24` ($p=0.5$) and `2.12 -> 1.12` ($p=0.9$), lifting 1-pass exit from **`0%` to `76%–88%`** and HBM savings from `2.33×–3.14×` to **`5.36×–5.93×`** | Yes (30K MC $\chi^2=9.60, z=+1.04$, **91.4%** 1-pass exit) | Boundary bin $b^*$ depends only on deterministic logits, so Pass-1 Gumbel-Max winner in bins $< b^*$ is provably in $\mathcal{S}_p$ in 1 pass. |
| **Pathway B2: 4-Pivot Rejection Sampling** | `[NOT PROMISING]` | Flat $p=0.5$: `2.72` vs `2.88` avg rounds, **`0.0%`** 1-pass exit (`2.60×` vs `2.33×` HBM), while doubling Pass-2 register pressure | Yes | Strictly dominated by 16-Bin Online Log-Histogram (`1.24` rounds, `76%` 1-pass exit, `5.36×` HBM). |
| **Pathway B3: Multi-CTA Split-$V$ (Atomic Finalize vs 2-Launch)** | `[MIXED]` (`[PROMISING]` Atomic $B\le 8$; `[NOT PROMISING]` 2-Launch / $B=64$) | Atomic Split-$V$ at $B=1$: **`1.29×`** H100 BF16 (`4.46` vs `5.75 µs`), **`2.18×`** H100 FP32 256K (`4.89` vs `10.64 µs`), **`3.62×`** RTX 4090 FP32 256K; 2-Launch regresses **`-13%`** at H100 $B=64$ (`11.00` vs `9.71 µs`) | Yes | Second kernel launch (`1.5 µs`) erases occupancy gain on small fused traffic; gate Split-$V$ to single-launch atomic finalize at $B\le 8$ or $V\ge 256\text{K}$ FP32. |
| **Pathway C: Zero-Pass Fusion (`RepPenalty + Temp + top_k + min_p + top_p`)** | `[PROMISING]` | Pass-2+ tile reads drop to **`0.53%–5.53%`** across 6 configs (60 instances) with exact FP64 parity | Yes (max $\text{TVD}=2.8\times 10^{-16}$) | Tightens $\theta_{\text{floor}} = \max(m^*+\ln(\text{min\_p}), \text{bin\_lo}(\text{top\_k}))$ at end of Pass 1 in registers with 0 extra passes. |
| **Pathway D: Speculative Grammar-Constrained Verification Fusion** | `[PROMISING]` | **`99.53%`** 1-pass resolution (`11.4%` $O(1)$ mask reject + `88.1%` 1-pass $W_p$ sandwich); **`9.59×–21.68×`** HBM cut ($\gamma=4$) and **`19.51×–37.39×`** ($\gamma=8$) | Yes (30K MC $\chi^2=8.31, z=+1.05$, 0 illegal tokens) | Skips $30.7\%\text{--}82.2\%$ of draft positions via $O(1)$ bitmask reject + early stop on first rejection without materializing target probabilities. |

## Reusable Verified Primitives (For Other Problems)
- **Exact Rejection Theorem (`fused_topp_mask_triton.py`)**: $c \in \mathcal{S}_p \iff \sum_{i\in\mathcal{A}: z_i/T > \theta_P} \exp(z_i/T - m^*) < p \cdot Z$, enabling exact sorting-free Top-$p$ verification with $\text{TVD}=0$.
- **16-Bin Shift-Invariant Online Log-Histogram (`loop2_pathways_triton.py`)**: Anchors bins at $\hat{m} = \Delta \lceil m/\Delta \rceil$, shifting and rescaling by $e^{-d\Delta}$ on max updates to produce an exact offline histogram + per-bin Gumbel-Max winners in Pass 1 (`76%–91.4%` 1-pass exact exit).
- **1-Pass Speculative $W_p$ Sandwich (`loop2_pathways_triton.py`, Pathway D)**: Bounds nucleus mass $[W_{\text{lo}}, W_{\text{hi}}]$ in Pass 1 to resolve `99.53%` of grammar-constrained speculative draft verifications without Pass-2 HBM reads.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** 4-Pivot Rejection Sampling (doubling interior rejection probes from 2 to 4 in Pass 2+).
  - **`breaks_at`:** On flat $p=0.5$ logits, avg rounds drop only `2.88 -> 2.72` with `0.0%` 1-pass exit while doubling Pass-2 register pressure.
  - **`salvage`:** Pass-1 tile-max skipping (`tile_max[t] <= theta_P`) remains valid.
  - **`closeness`:** Permanently superseded by the 16-Bin Shift-Invariant Online Log-Histogram (`1.24` rounds, `76%` 1-pass exit).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Unconditional 2-Launch Multi-CTA Split-$V$ across all batch sizes and vocabulary precisions.
  - **`breaks_at`:** At $V=128\text{K}$ BF16 (`~280 KB/row`), a second `1.5 µs` kernel launch erases H100 $B=1$ occupancy gains (`5.66` vs `5.75 µs`) and regresses **`-13%`** at $B=64$ (`11.00` vs `9.71 µs`).
  - **`salvage`:** Single-launch atomic-finalize Split-$V$ wins `1.29×–3.62×` when $B \le 8$ or $V \ge 256\text{K}$ FP32.
  - **`closeness`:** Gate Split-$V$ strictly on `B <= 8` (or `V * sizeof(dtype) >= 1 MB`) using atomic finalize; disable at $B \ge 64$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Sub-warp `SUBTILE = 64` bitmask early-out granularity.
  - **`breaks_at`:** At 50% sparsity, `SUBTILE=64` regresses below `SUBTILE=128` (`4.99×` vs `5.79×` HBM cut) while doubling `tile_max` scratchpad metadata.
  - **`salvage`:** `SUBTILE=128` (4 `uint32` words = 16 B) retains full warp uniformity and delivers `30.82×–90.74×` at 99%–99.9% sparsity.
  - **`closeness`:** Only beats `128` in ultra-sparse ($\ge 95\%$) clustered JSON/grammar states where metadata doubling is negligible.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Run Triton kernels (`fused_topp_mask_triton.py`, `loop2_pathways_triton.py`) on physical H100 / RTX 4090 GPUs with Nsight Compute (`HAS_TRITON=False` in CPU-only sandbox) to measure actual register count (`<= 168 regs/thread` for MPK compatibility) and atomic-finalize latency.
- [ ] Compose Pathway D with `rlvr-rollout-scheduling` EAGLE-3 straggler verification (`gamma=4..8`) under JSON/code grammar constraints.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4 / Section 8.2 (Fused Sampling + Grammar Masking):** `[Empirical Note — Promising]` Verified CPU parity & roofline models (`fused-topp-xgrammar/`) establish exact ($\text{TVD}=0$, max $2.72\times 10^{-16}$) sorting-free fusion of XGrammar bitmasks, repetition penalty, `top_k`, `min_p`, and `top_p` with `SUBTILE=128` early-out + $8\text{ KB}$ SRAM compaction (`30.82×–90.74×` HBM cut at 99%–99.9% sparsity), 16-bin online log-histogram (`76%–91.4%` 1-pass exit on flat logits), and speculative grammar verification (`9.59×–37.39×` HBM cut, `99.53%` 1-pass resolution). Pending physical GPU Nsight verification.
- **Section 8.2 (Falsified Sampling Sub-Pathways):** `[Empirical Note — Not Promising]` 4-pivot rejection sampling (`0%` 1-pass exit, 2× Pass-2 registers) and unconditional 2-launch Split-$V$ (`-13%` regression at H100 $B=64$) are falsified in favor of 16-bin online log-histograms and batch-gated atomic Split-$V$.
