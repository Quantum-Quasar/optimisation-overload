# Formal Proofs & Derivations: Fine-Grained MoE Segmentation & Shared-Expert Isolation

## 1. Exact Parameter & FLOP Invariance under $m$-Way Segmentation
Splitting $E$ coarse experts of width $d_{\text{ff}}$ into $mE$ fine-grained experts of width $d_{\text{ff}}/m$ while scaling active top-$k$ to $mk$ preserves both total parameters ($mE \cdot (d_{\text{ff}}/m) = E d_{\text{ff}}$, Theorem 10) and active FLOPs per token ($mk \cdot (d_{\text{ff}}/m) = k d_{\text{ff}}$, Theorem 3), while expanding combinatorial expressivity from $\binom{E}{k}$ to $\binom{mE}{mk}$.

## 2. Shared-Expert All-to-All Traffic Reduction
Isolating $N_s$ always-active shared experts locally on every GPU leaves $k_r = k_{\text{total}} - N_s$ routed experts traversing All-to-All. For $N_s=2, k_{\text{total}}=8$, routed All-to-All bytes drop by an exact $25\%$ ($6/8 = 3/4$, Theorem 1), and local shared-expert GEMMs overlap with remote All-to-All dispatch (Theorem 7).

## 3. Small-GEMM Arithmetic Intensity Wall (`Ne = 1024`)
At $N_e = 1024$, average tokens per expert drop by $8\times$ relative to $N_e = 128$ (Theorem 6), pushing expert GEMMs below the H100 Tensor Core ridge point (~140 FLOPs/byte) and exploding dispatch metadata latency. Hence the Pareto frontier peaks cleanly in $N_e \in \{64, 128, 256\}$.
