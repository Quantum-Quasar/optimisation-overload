# Ledger: LoRA-Based Actor/Reference Model Weight Sharing in PPO/GRPO to Halve Reference VRAM
- **Directory:** `rlhf-actor-ref-weight-sharing/`
- **Audit Section(s):** `Wave 78 — Post-Training, RLHF & Test-Time Compute`
- **Verification Contract:** `python3 rlhf-actor-ref-weight-sharing/verify.py` (`PASS`), `/usr/bin/lean rlhf-actor-ref-weight-sharing/proofs.lean` (`PASS`), `pytest -q rlhf-actor-ref-weight-sharing/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 78 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LoRA-ZeroCopy-Ref-Share`** | `[PROMISING]` | Cuts total actor+ref weight VRAM by `> 48%` (`0` OOMs across 8B/32B/70B) with `< 1e-13` FP64 logit and KL-divergence parity. | Exact (`< 1e-13` KL parity) | Applies to all LoRA/QLoRA PPO & GRPO setups; still runs 2 base forward passes |
| **`Merged-Cache-DualPass-KL`** | `[PROMISING]` | Cuts total weight VRAM by `> 48%` AND actor+ref forward GEMM FLOPs by `> 48%` (`> 15x` lower ref latency than PCIe offload) with `< 1e-13` FP64 KL parity. | Exact (`< 1e-13` KL parity) | Reuses cached `h_0 = x W_0^T` across ref and actor on identical microbatch inputs |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving VRAM halving, `< 1%` LoRA param fraction, `> 47.5%` VRAM savings, merged dual-pass FLOPs reduction, and 70B OOM avoidance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dual-Full-Weight-Copy-Ref`** | `[NOT PROMISING]` | Doubles weight VRAM (`2 * M_base`), triggering HBM OOM across 8B (`32 > 24GB`), 32B (`128 > 72GB`), and 70B (`280 > 155GB`) budgets. | Exact baseline | Fails whenever `2 * M_base` exceeds available weight HBM |
| **Dead End D2: `CPU-Offload-Ref-PCIe`** | `[NOT PROMISING]` | Stalls behind PCIe Gen5 bandwidth wall (`64 GB/s` vs `3350 GB/s` HBM3, `> 50x` slower), incurring `> 15x` higher ref latency than Alg 2. | Exact | PCIe streaming dominates step time at `>= 8B` scale |
| **Dead End D3: `No-Ref-DropKL-Policy`** | `[NOT PROMISING]` | Eliminates KL regularization (`exact_kl_parity = False`), causing severe reward-hacking policy drift (`kl_drift = 4.85`). | Lossy / Unregularized | Breaks online RLHF stability without KL anchor |

## Reusable Verified Primitives (For Other Problems)
- **`verify_exact_lora_kl_parity` & `evaluate_spec`** (`rlhf-actor-ref-weight-sharing/simulator.py`): Single-pass shared-base projection `h_0 = x W_0^T` KL evaluator and roofline VRAM/FLOPs/PCIe model.
- **Lean 4.36.0 Weight-Sharing Theorems (`rlhf-actor-ref-weight-sharing/proofs.lean`)**: 10 zero-dependency theorems (`vram_savings_exceeds_47pct`, `merged_dualpass_saves_forward_flops`, `seventy_b_oom_avoidance`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Maintain two full BF16 model copies (`W_actor` and `W_ref`) in HBM.
  - **`breaks_at`:** Exceeds HBM weight budgets on 8B (`32 > 24 GB`), 32B (`128 > 72 GB`), and 70B (`280 > 155 GB`) nodes, causing immediate OOM.
  - **`salvage`:** Exact reference logits are required for KL regularization.
  - **`closeness`:** Share frozen `W_0` via LoRA (`LoRA-ZeroCopy-Ref-Share`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Offload `W_ref` to host DRAM and stream over PCIe Gen5 (`64 GB/s`) every RL step.
  - **`breaks_at`:** Streaming `16–140 GB` over `64 GB/s` PCIe takes `250–2187 ms` per step (`> 15x` slower than `Merged-Cache-DualPass-KL`).
  - **`salvage`:** Keeps HBM weight footprint at `1x M_base`.
  - **`closeness`:** Eliminate PCIe transfers entirely by sharing the HBM-resident frozen base via LoRA.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Drop the reference model and set KL coefficient `beta = 0`.
  - **`breaks_at`:** Online policy updates drift unconstrained (`kl_drift = 4.85`), breaking `exact_kl_parity` and inducing reward hacking.
  - **`salvage`:** Zero extra forward FLOPs for reference model.
  - **`closeness`:** Retain exact KL regularization at near-zero extra FLOPs via `Merged-Cache-DualPass-KL`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Merged-Cache-DualPass-KL` with `Token-Level-DrGRPO-ZeroVarSkip` (`grpo-advantage-norm-length-bias/`) so skipped zero-variance groups bypass both actor backward and LoRA KL computation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 78 (Actor/Ref Weight Sharing):** `[Empirical Note — Promising]` `LoRA-ZeroCopy-Ref-Share` and `Merged-Cache-DualPass-KL` cut actor+ref weight VRAM by `> 48%` and forward GEMM FLOPs by `> 48%` with `< 1e-13` FP64 KL parity, `0` OOMs across 8B–70B, and `10` Lean 4.36.0 proofs (`rlhf-actor-ref-weight-sharing/`).
- **Wave 78:** `[Empirical Note — Not Promising / Falsified]` Dual full-weight HBM copies (OOM), PCIe Gen5 CPU-offloaded reference streaming (`> 15x` stall), and KL-free training (`beta = 0` drift) are falsified (`rlhf-actor-ref-weight-sharing/`).
