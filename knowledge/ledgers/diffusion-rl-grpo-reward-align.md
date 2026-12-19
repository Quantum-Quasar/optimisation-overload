# Ledger: Adjoint-State Checkpointed Reverse-SDE GRPO for Diffusion Alignment
- **Directory:** `diffusion-rl-grpo-reward-align/`
- **Audit Section(s):** `Wave 60 — Memory-Efficient Reverse-SDE GRPO via Adjoint-State Checkpointing`
- **Verification Contract:** `python3 diffusion-rl-grpo-reward-align/verify.py` (`PASS`)
- **Last Updated:** Wave 60 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Adjoint-Checkpointed-Reverse-SDE-GRPO` | `[PROMISING]` | `34.4 GB <= 80 GB` VRAM (`10x` act reduction), `<1e-12` FP64 gradient parity vs BPTT | Exact gradient parity (`<1e-10`) | `k=4` segment checkpoints + deterministic Philox noise replay |
| `Noise-Shared-Importance-Clipped-FlowGRPO` | `[PROMISING]` | `25.2 GB` VRAM, `5x` fewer backward steps (`S=8/40`), `>10x` lower variance, bounded KL | Stratified unbiased estimator | Antithetic noise pairing + clipped GRPO stabilizes flow alignment |
| `Full-BPTT-Reverse-SDE-GRPO` | `[NOT PROMISING]` | `200.0 GB` VRAM (`2.5x` over 80 GB H100 — OOM) | Exact gradient | Retaining all `T=40` DiT activation graphs blows single-GPU HBM |
| `Naive-Last-Step-Truncated-GRPO` | `[NOT PROMISING]` | `<30%` of FlowGRPO reward gain | Biased (truncated) | Drops early-step trajectory gradients governing global structure |
| `Unclipped-High-Variance-REINFORCE-Diffusion` | `[NOT PROMISING]` | `>10x` grad variance, `>3x` KL explosion | Unbiased but unstable | Missing group-relative baseline and PPO/GRPO ratio clipping |

## Reusable Verified Primitives (For Other Problems)
- **`Philox-Adjoint-Segment-Checkpointing`**: Storing `k` trajectory boundary states and replaying deterministic Euler-Maruyama noise per segment achieves `T/k` activation memory reduction with `<1e-12` FP64 gradient parity (`simulator.py`, `proofs.lean` Theorems 2–3, 5).
- **`Antithetic-Clipped-GRPO-Estimator`**: Pairing `(+\epsilon, -\epsilon)` noise rollouts with zero-sum group-relative advantages and `[1-eps, 1+eps]` ratio clipping cuts variance `>10x` and bounds KL (`simulator.py`, `proofs.lean` Theorems 6–9).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Full-BPTT-Reverse-SDE-GRPO` — store all `T=40` DiT activation graphs for backpropagation through the full reverse SDE.
  - **`breaks_at`:** `T >= 14` steps on an 80 GB H100 (`200.0 GB` at `T=40`, `2.5x` OOM).
  - **`salvage`:** Exact ground-truth gradient oracle for unit-testing checkpointed adjoint implementations.
  - **`closeness`:** Only viable for tiny distilled 4-step generators (`T <= 4`) or multi-node activation offloading.
- **`kind`:** `false_step`
  - **`strategy`:** `Naive-Last-Step-Truncated-GRPO` — backpropagate reward gradients only through the final 2 denoising steps (`t = 38, 39`).
  - **`breaks_at`:** Multi-step flow/diffusion trajectories (`T >= 20`), achieving `<30%` of FlowGRPO reward gain because early denoising steps (`t = 0..25`) control global composition.
  - **`salvage`:** Low `25.2 GB` VRAM footprint is preserved by stratified `S=8/40` subsampling without sacrificing early-step coverage.
  - **`closeness`:** Only effective for pixel-level local sharpening rewards that depend exclusively on high-frequency late steps.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Unclipped-High-Variance-REINFORCE-Diffusion` — optimize raw unnormalized rewards without group-relative baseline or importance-ratio clipping.
  - **`breaks_at`:** Exceeds `10x` gradient variance and `3x` KL divergence within 18 optimization steps, destabilizing the generator policy.
  - **`salvage`:** Policy-gradient score-function identity remains valid once paired with group-relative baseline + `[1-eps, 1+eps]` clipping.
  - **`closeness`:** Requires `10x` smaller learning rate and `>64` rollouts per step to avoid KL collapse.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Noise-Shared-Importance-Clipped-FlowGRPO` with FP8 DiT activation quantization inside each adjoint segment to enable `T=80` 10-second video rollouts on a single 80 GB H100.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 60:** `[Empirical Note — Promising]` Adjoint-state checkpointing (`k=4`) cuts 12B DiT reverse-SDE GRPO activation memory by `10x` (`34.4 GB <= 80 GB`) with `<1e-12` exact FP64 gradient parity vs. full BPTT (`200 GB` OOM), and adding stratified `S=8/40` subsampling + antithetic noise pairing (`FlowGRPO`) adds a `5x` backward-step speedup at `25.2 GB` VRAM.
