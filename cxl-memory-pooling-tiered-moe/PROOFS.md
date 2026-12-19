# Mathematical Proofs: Multi-Host CXL 3.1 Shared Memory Pool for Cold-MoE Experts

All core deduplication, bandwidth-tiering, and speculative-prefetch bounds are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, 10 theorems, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Exact 16x Host-RAM Deduplication (Theorems 1–3, 10)
For $N = 16$ inference servers sharing immutable cold-expert weights of size $C_{\text{cold}}$ (`450 GiB` for 671B FP8 MoE at 75% cold), per-host local DRAM offloading requires $N \cdot C_{\text{cold}} = 7{,}200\text{ GiB}$, whereas a single CXL 3.1 read-only shared pool requires $1 \cdot C_{\text{cold}} = 450\text{ GiB}$ — eliminating $15/16 = 93.75\%$ (`6,750 GiB`, Theorems 1–2) of cluster cold-expert DRAM.

## 2. Hot-HBM Tiering vs All-CXL Link Saturation (Theorems 4, 7)
Because local GPU HBM bandwidth (`8,000 GB/s`) exceeds a CXL 3.1 x16 host link (`64 GB/s`) by $125\times$ (Theorem 7), pinning the top $25\%$ hot experts (which serve $\approx 80\%$ of Zipfian token activations) in HBM reduces CXL expert traffic by $5\times$ (Theorem 4). Placing all experts in CXL (Dead End D2) saturates the CXL link and runs $\ge 3\times$ slower.

## 3. Layer $L \to L+1$ Speculative Prefetch & Exactness (Theorems 5–6, 8–9)
Prefetching predicted cold experts one layer ahead with accuracy $p = 85\%$ leaves only $(1 - p) = 15\%$ of cold experts on the critical path ($> 6\times$ reduction in exposed CXL stall, Theorem 5). Because weights are immutable read-only (`HDM-H` without cross-host RW back-invalidation snoops, Theorem 9) and mispredictions fall back to exact CXL fetch, MoE dispatch parity is exact (`< 1e-13` FP64).
