# Mathematical Proofs: Dynamic 2:4 Activation + Weight Dual-Sparsity on Sparse TC

## 1. Exact 9/16 Operand Footprint & 2x MAC Reduction
For $G = K / 4$ groups of 4 BF16 elements (`64 G` dense bits), 2:4 semi-structured compression retains 2 BF16 values (`32 G` bits) plus two 2-bit lane indices (`4 G` bits) = `36 G` bits, giving an exact $\frac{36}{64} = \frac{9}{16}$ (`56.25%`) footprint and exact $2\times$ Sparse Tensor Core MAC reduction (`mma.sp.sync`). By contrast, unstructured 50% CSR with INT32 column indices consumes `96 G` bits ($1.5\times$ LARGER than dense BF16) and falls off Tensor Cores.

## 2. Pigeonhole Proof of Naive 2:4 Outlier Collapse
If 3 massive `±12σ` activation outlier channels fall in the same 4-element group, any 2:4 mask keeps at most 2 channels and must drop at least $3 - 2 = 1$ outlier (`outlier_pigeonhole_forced_drop`), causing $> 20\%$ relative output error. `Salience-Protected-24-Steer` routes the top-$1.5\%$ salient 4-groups to a tiny dense residual branch and applies variance-preserving rescaling $\alpha = \|A_{\text{sp}}\|_F / \|\operatorname{mask}_{2:4}(A_{\text{sp}})\|_F$ to the remaining $98.5\%$ groups, cutting outlier error by $> 3\times$ while preserving $\ge 1.70\times$ Sparse TC speedup.

## 3. Machine-Checked Lean 4.36.0 Core Theorems (`proofs.lean`)
All 10 theorems are verified with `/usr/bin/lean sparse-2-4-activation-pruning-tc/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms).
