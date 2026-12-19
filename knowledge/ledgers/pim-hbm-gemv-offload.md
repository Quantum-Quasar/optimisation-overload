# Ledger: HBM-PIM / AiM Bank-Level GEMV Offload vs GPU Tensor Cores
- **Directory:** `pim-hbm-gemv-offload/`
- **Audit Section(s):** Sec 5.3 / Wave 21 Frontier (Processing-in-Memory Decode Offload)
- **Verification Contract:** `python3 pim-hbm-gemv-offload/verify.py` (`PASS`) | `python3 -m pytest pim-hbm-gemv-offload/` (`PASS`) | `$HOME/.elan/bin/lean pim-hbm-gemv-offload/proofs.lean` (`PASS`)
- **Last Updated:** Loop 21 / Wave 21 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HybPIM-BatchRouter` (Bank-Striped PIM $B \le B^*_{\text{PIM}}$ + Zero-Copy GPU Fallback + Thermal Gate)** | `[PROMISING]` | **`5.33×`** H100 FP16 $B=1\text{--}2$ (`42.07 -> 7.89 µs`), **`3.74×`** $B=4$, **`1.98×`** $B=8$, **`1.02×`** $B=16$; **`4.69×`** B200 FP16 $B=1\text{--}2$ (`18.78 -> 4.00 µs`) to **`1.04×`** $B=12$; **`3.24×`** H100 INT4 $B=1$; **`1.00×`** zero-regression GPU fallback for all $B > B^*_{\text{PIM}}$ and prefill $L \ge 128$ | Yes (`0.00e+00` FP16 / `5.06e-16` INT4 FP64 parity) | $8192 \times 8192$ Llama-3-70B linear layers, H100/B200 `6×` internal HBM-PIM BW |
| **Pure Lean 4.37.1 Formal Roofline & Thermal Proofs (`proofs.lean`)** | `[PROMISING]` | **`8/8`** pure `Init` theorems (`exit 0`, `0` `sorry`, `0` `import Mathlib`, `0` custom axioms): `alpha` BW ceiling, exact $B^*_{\text{PIM}}$ crossover inequality, un-striped traffic blowup, `min(T_pim, T_gpu)` dominance, and thermal channel bound | Yes (machine-checked) | Pure Lean 4.37.1 `Init` core |
| **INT4 (W4A16) Bank-Striped PIM Offload** | `[MIXED]` | Delivers **`3.24×`** ($B=1$) and **`1.93×`** ($B=2$) on H100, but `4×` smaller weight bytes shrink $B^*_{\text{PIM}}$ **`4×`** (`16 -> 4` H100; `12 -> 3` B200), restricting PIM to ultra-low batch $B \le 3\text{--}4$ | Yes (`5.06e-16` parity) | Narrow decode window compared to FP16 PIM |
| **Naive All-Batch PIM Offload ($B > B^*_{\text{PIM}}$)** | `[NOT PROMISING]` | Compute-starved past $B^*_{\text{PIM}}$: regresses to **`0.52×`** ($B=32$) and **`0.26×`** ($B=64$) on H100 FP16, **`0.41×`** ($B=32$) on B200 FP16, and **`0.57×`** ($B=8$) on H100 INT4 | Yes (roofline) | DRAM-process MAC peak (`53.6–96.0 TFLOPS`) $\ll$ GPU Tensor Cores (`989–2250 TFLOPS`) |
| **Prefill Offload ($L \ge 128$) on HBM-PIM** | `[NOT PROMISING]` | **`7.46×–18.02×` slower** on H100 (`322.97–1288.29` vs `43.32–71.48 µs`) and **`9.36×–22.10×` slower** on B200 (`180.68–719.13` vs `19.30–32.54 µs`) | Yes (roofline) | Compute-bound regime where GPU Tensor Cores dominate by `18×–23×` |
| **Naive Un-Striped (K-Split) PIM Weight Layout** | `[NOT PROMISING]` | Inflates external HBM pin traffic **`11.33×`** (`139,264` vs `12,288` B at $R=16$) and slows PIM `1.61×–1.90×` across all $B$, inverting below GPU at $B=12$ (`0.72×` H100 FP16) and $B=4$ (`0.59×` H100 INT4) | Yes (`0.00e+00` parity) | Cross-bank FP32 partial-sum reduction saturates external HBM pins |

## Reusable Verified Primitives (For Other Problems)
- **`hybpim_batch_router(spec, wl, batch_tokens, thermal_headroom_ratio)` (`pim-hbm-gemv-offload/hardware_model.py`)**: Exact batch-crossover ($B^*_{\text{PIM}} = b_w P_{\text{PIM}} / (2\,\text{BW}_{\text{ext}})$) + thermal power-envelope router for hybrid GPU/HBM-PIM serving stacks.
- **`bank_striped_pim_gemv` & `quantize_int4_group` (`pim-hbm-gemv-offload/gemv_parity.py`)**: Output-stationary row-partitioned bank-striped GEMV reference (`0` cross-bank reduction bytes, `<1e-13` FP64 parity).
- **Lean 4 Roofline & Thermal Proofs (`pim-hbm-gemv-offload/proofs.lean`)**: 8 reusable pure `Init` theorems for memory-bound offload crossover and hybrid router dominance.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Routing all decode batches to HBM-PIM without batch-size crossover gating.
  - **`breaks_at`:** Exact crossover $B^*_{\text{PIM}} = 16$ (H100 FP16), $12$ (B200 FP16), $4$ (H100 INT4), and $3$ (B200 INT4); by $B=32$, H100 FP16 PIM regresses to **`0.52×`** (`81.64` vs `42.38 µs`) and B200 FP16 to **`0.41×`** (`46.07` vs `18.91 µs`).
  - **`salvage`:** Bank-striped PIM remains `1.98×–5.33×` faster on H100 FP16 for $B \in [1, 8]$ and `1.51×–4.69×` faster on B200 FP16 for $B \in [1, 8]$.
  - **`closeness`:** Gate offload strictly on $B \le B^*_{\text{PIM}}$ via `HybPIM-BatchRouter` with zero-copy GPU fallback.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Executing prefill ($L \ge 128$ tokens) on HBM-PIM bank-level MAC units.
  - **`breaks_at`:** At $L=128$, H100 PIM drops to **`0.13×`** (`7.46×` slower: `322.97` vs `43.32 µs`) and B200 PIM to **`0.11×`** (`9.36×` slower), worsening to **`18.02×–22.10×` slower** at $L=512$.
  - **`salvage`:** Weights remain resident in HBM in bank-striped row-major order, enabling zero-copy GPU Tensor Core prefill without layout transposition.
  - **`closeness`:** Route all prefill ($L > B^*_{\text{PIM}}$) unconditionally to GPU Tensor Cores.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Column-partitioned (K-split) un-striped PIM weight layout across $R=16$ banks requiring host-side partial-sum reduction.
  - **`breaks_at`:** Inflates external HBM pin traffic **`11.33×`** (`139,264` vs `12,288` B) and incurs `1.85×` bank-conflict stalls, cutting $B=1$ H100 speedup from `5.33×` to `3.07×` and inverting below Pure GPU at $B=12$ (`0.72×` H100 FP16), $B=8$ (`0.84×` B200 FP16), and $B=4$ (`0.59×` H100 INT4).
  - **`salvage`:** Numerically identical (`0.00e+00` FP64 rel L2) to dense reference.
  - **`closeness`:** Enforce output-stationary row-partitioned bank striping (`M / N_banks` full rows per bank, `0` cross-bank reduction bytes).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Running sustained batched HBM-PIM without stack thermal power-envelope gating under constrained thermal headroom (`50%` headroom = `71 W` H100 / `114 W` B200).
  - **`breaks_at`:** At $B \ge 4$ on H100, active PIM power hits `80.9 W > 71.0 W` (forcing `1.34×` thermal throttling or DRAM refresh-rate doubling above $85^\circ\text{C}$).
  - **`salvage`:** $B=1$ (`56.6 W <= 71.0 W`) remains thermally feasible at full `5.33×` speedup.
  - **`closeness`:** Enforce `HybPIM-BatchRouter` thermal gating (`P_dram + P_pim <= P_cap`), falling back to GPU Tensor Cores when stack headroom is exceeded.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `HybPIM-BatchRouter` ($B \le B^*_{\text{PIM}}$) with `disaggregated-pd-routing` so decode replicas run on HBM-PIM at low batch while prefill replicas stay pure GPU Tensor Cores.
- [ ] Evaluate bank-striped PIM for MoE sparse-expert decode where per-expert effective batch $B_{\text{exp}} = B \cdot k / E$ stays $\le B^*_{\text{PIM}}$ even at global batch $B = 64\text{--}128$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 5.3 (Wave 21 HBM-PIM GEMV Offload):** `[Empirical Note — Promising]` `HybPIM-BatchRouter` (row-partitioned bank-striped HBM-PIM for $B \le B^*_{\text{PIM}}$ + zero-copy GPU fallback + thermal gating) delivers **`5.33×`** (H100 FP16 $B=1\text{--}2$), **`4.69×`** (B200 FP16 $B=1\text{--}2$), and **`3.24×`** (H100 INT4 $B=1$) decode speedup with `0.00e+00`/`5.06e-16` FP64 parity and `1.00×` zero-regression fallback past exact crossovers ($B^*=16/4$ H100, $12/3$ B200), backed by **8 pure Lean 4.37.1 `Init` theorems**.
