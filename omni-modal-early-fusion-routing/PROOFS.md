# Mathematical Proofs & Complexity Analysis: `omni-modal-early-fusion-routing`

All 8 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Zero-Drop Modality-Stratified Capacity Guarantee (`stratified_floor_zero_drop`)
Let an early-fusion Omni batch contain $N = \sum_{m \in \{\text{text, audio, image, video}\}} N_m$ tokens routed Top-$k$ across $E$ experts. Under `ModSinkhorn-MoE`, each modality $m$ solves a doubly-scaled optimal transport problem with uniform expert column targets $N_m / E$ and per-modality expert capacity cap $c_m = \lceil k N_m / E \rceil$. Because $E \cdot c_m \ge k N_m$, the capacity overflow $\max(0, k N_m - E c_m) = 0$, guaranteeing **0% minority-modality token drops**.

## 2. Why Global Top-$k$ Collapses (`global_topk_minority_starvation`)
In unified Omni batches where visual tokens (Video + Image) constitute $\ge 87.5\%$ of sequence length ($896 / 1024$) and share a small set of high-norm attractor experts $S_{\text{hot}}$ with aggregate capacity $C_{\text{hot}}$, whenever visual demand $D_{\text{vis}} > C_{\text{hot}}$, the hot pool saturates with overflow $D_{\text{vis}} - C_{\text{hot}} > 0$ and residual capacity $0$. Minority Text/Audio tokens routed to $S_{\text{hot}}$ are deterministically dropped.

## 3. Why Hard Modality Silos Fail (`siloed_moe_idle_waste`)
Partitioning $E = 4s$ experts into 4 disjoint static silos eliminates drops but drives cross-modal expert co-activation to $0$ (preventing early-fusion audio-visual and text-image grounding) and leaves $3s$ ($75\%$) of experts idle during unimodal bursts, creating severe load CV under skewed batches.

## 4. Information-Density Token-Budget Reduction (`infobudget_strict_flops_reduction`)
Partitioning tokens into $N_{\text{act}}$ active tokens (all Text, all Audio, plus high-novelty Image/Video patches) and $N_{\text{bg}}$ redundant static background patches routed to a lightweight residual gate ($c_{\text{bg}} \ll c_{\text{moe}}$) reduces total FLOPs strictly by $N_{\text{bg}}(c_{\text{moe}} - c_{\text{bg}}) > 0$. At $N=1024$ with $N_{\text{bg}} \approx 560$, active Top-2 expert slots drop from $2048$ to $928$ ($>2.2\times$ reduction) with zero loss of minority-modality semantics, unlike uniform random pruning (`uniform_pruning_destroys_minority`) which drops $N_{\min}/2$ dense Text/Audio tokens.
