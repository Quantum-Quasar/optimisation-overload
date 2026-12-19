# Formal Proofs & Derivations: Dropless MegaBlocks BCSR Grouped GEMM

## 1. Exact Dropless Coverage & Tight Padding Bound
For expert $e \in \{1,\dots,E\}$ receiving $n_e$ routed tokens with BCSR block height $B \ge 1$:
$$T_e = \left\lceil \frac{n_e}{B} \right\rceil = \left\lfloor \frac{n_e + B - 1}{B} \right\rfloor, \qquad P_e = T_e \cdot B.$$
By Euclidean division, $n_e \le P_e < n_e + B$, which guarantees:
1. **Zero token dropping** ($\text{drops} = 0$, Theorem 1 in `proofs.lean`).
2. **Bounded tail padding** ($\sum_{e=1}^E (P_e - n_e) \le E(B - 1)$, Theorems 2–3).

## 2. Dynamic Tile-Height Adaptation + Split-K Load Balance
When fine-grained MoE ($E \in \{64, 128\}$) reduces mean load $\bar{n} = Tk / E < 64$, fixed $B=128$ inflates tail padding up to $E \cdot 127$. Selecting $B^* \in \{32, 64, 128\}$ cuts worst-case tail padding by up to $4\times$ (Theorem 4) while preserving Tensor Core MMA tiles (`16x16` sub-tiles), and Split-K partitions skewed heavy-expert tiles across SMs to eliminate wave quantization.

## 3. Machine-Checked Lean 4.36.0 Verification
All 10 theorems in `proofs.lean` compile cleanly under `/usr/bin/lean moe-dropless-megablocks-bcsr/proofs.lean` using pure Lean 4.36.0 `Init` (`0` Mathlib, `0` `sorry`, `0` custom axioms).
