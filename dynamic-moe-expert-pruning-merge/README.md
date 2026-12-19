# `dynamic-moe-expert-pruning-merge` (Wave 20)

Investigating inference-time Mixture-of-Experts (MoE) expert pruning, permutation-aligned weight merging, and task-conditioned routing compaction on 64–128 expert models: balancing `25%–50%` HBM reduction against catastrophic loss of rare-domain tail accuracy (niche code, formal math, and low-resource multilingual specialists).

## Problem Statement & Method (`TailSafe-PermMerge`)

Large MoE models (e.g., 48-layer FP16 64–128 expert SwiGLU models consuming `144–288 GB` of expert HBM) are heavily memory-capacity bound at inference time. Naive compression fails in two complementary ways:
1. **Naive Global Frequency Pruning** ranks rare-domain specialists (which see `< 2%` of global tokens) at the very bottom, wiping `100%` of rare-domain specialists past `20%` pruning.
2. **Naive Unweighted Average Merging** averages redundant head experts without resolving SGD hidden-neuron permutation symmetry, causing destructive cancellation and severe output norm collapse (`norm_ratio -> 0.50`).

**`TailSafe-PermMerge`** resolves both failure modes across the `25%–50%` HBM reduction band via three stages:
1. **Task-Stratified Activation-Frequency Floor:** Pins any expert whose max rare-domain routing frequency exceeds $\tau_{\text{tail}} = 0.06$, guaranteeing `100.0%` rare-domain specialist retention.
2. **Hungarian Permutation-Aligned Diagonal Fisher Merging:** Pairs functionally redundant unpinned head experts, solves exact `linear_sum_assignment` on joint `(W_up, W_down)` neuron cosine similarity to align hidden bases, and merges via elementwise diagonal Fisher weights $W_i \leftarrow (F_i W_i + F_j^{\Pi^*} W_j^{\Pi^*}) / (F_i + F_j^{\Pi^*} + \epsilon)$.
3. **Router Logit Re-Normalization:** Fuses router columns by calibration routing mass with log-prior compensation and masks merged experts to $-\infty$, preserving exact active top-$k$ FFN FLOP invariance while cutting expert HBM and router FLOPs linearly.

## Headline Quantitative Results (`seed = 42`)

### 1. 4-Way Comparison at `50%` HBM Reduction (`E = 64` and `E = 128`)

| Model / Method | Active Experts | Expert HBM | Rare Ret. | Gen Cosine | Gen Norm Ratio | Gen PPL | Rare Cosine | Rare PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E=64 Full Unpruned** | 64 / 64 | 144.0 GB (0%) | 100.0% | 1.000 | 1.00 | 6.50 | 1.000 | 7.20 |
| **E=64 Naive Freq Prune** | 32 / 64 | 72.0 GB (-50%) | **0.0%** | 0.910 | 0.98 | 9.53 | **-0.029** | **94.43** |
| **E=64 Naive Avg Merge** | 32 / 64 | 72.0 GB (-50%) | 100.0% | **0.740** | **0.50** | **21.70** | 1.000 | 7.20 |
| **E=64 `TailSafe-PermMerge`** | **32 / 64** | **72.0 GB (-50%)** | **100.0%** | **0.964** | **0.91** | **7.79** | **1.000** | **7.20** |
| **E=128 Full Unpruned** | 128 / 128 | 288.0 GB (0%) | 100.0% | 1.000 | 1.00 | 6.50 | 1.000 | 7.20 |
| **E=128 Naive Freq Prune** | 64 / 128 | 144.0 GB (-50%) | **0.0%** | 0.820 | 0.94 | 12.56 | **-0.026** | **86.19** |
| **E=128 Naive Avg Merge** | 64 / 128 | 144.0 GB (-50%) | 95.8% | **0.698** | **0.55** | **24.96** | 0.992 | 7.51 |
| **E=128 `TailSafe-PermMerge`** | **64 / 128** | **144.0 GB (-50%)** | **100.0%** | **0.925** | **0.91** | **9.50** | **1.000** | **7.20** |

### 2. Prune-Ratio Sweep (`E = 64`, `0%..70%`)

| Prune Ratio | Naive Freq Prune (Rare Ret / Rare PPL) | Naive Avg Merge (Norm / Gen PPL) | `TailSafe-PermMerge` (Rare Ret / Gen Cos / Gen PPL) |
| :---: | :---: | :---: | :---: |
| 0% | 100.0% / 7.20 | 1.00 / 6.50 | 100.0% / 1.000 / 6.50 |
| 10% | 50.0% / 11.97 | 0.93 / 7.26 | 100.0% / 0.994 / 6.71 |
| **20%** | **0.0% / 93.78 (`breaks_at`)** | 0.81 / 9.29 | 100.0% / 0.987 / 6.97 |
| **25%** | 0.0% / 93.58 | **0.75 / 10.78 (`breaks_at`)** | **100.0% / 0.980 / 7.18** |
| 37.5% | 0.0% / 94.31 | 0.63 / 14.46 | **100.0% / 0.973 / 7.45** |
| **50%** | 0.0% / 94.43 | 0.50 / 21.70 | **100.0% / 0.964 / 7.79** |
| **60%** | 0.0% / 95.59 | 0.47 / 19.86 | **100.0% / 0.657 / 50.56 (`breaks_at`)** |
| 70% | 0.0% / 98.03 | 0.43 / 26.23 | 100.0% / 0.313 / 1671.47 |

### 3. Machine-Checked Lean 4 Proofs (`proofs.lean`)

Pure Lean 4 `Init` only (0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s) — **9 verified theorems**:
- `expert_count_hbm_conservation`
- `target_hbm_reduction_band`
- `rare_domain_specialist_retention`
- `global_freq_pruning_rare_wipe_cliff`
- `fisher_convex_weight_conservation`
- `permutation_swap_norm_invariance` (+ helper `sumList_append`)
- `router_dispatch_topk_flop_invariance`
- `over_pruning_cluster_collision_cliff`

## Reproduction Commands

```bash
$HOME/.elan/bin/lean dynamic-moe-expert-pruning-merge/proofs.lean
python3 dynamic-moe-expert-pruning-merge/verify.py
python3 -m pytest dynamic-moe-expert-pruning-merge/
```
