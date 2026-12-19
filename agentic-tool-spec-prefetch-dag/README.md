# Speculative Tool-Call & RAG Prefetching over Dynamic Agentic DAGs (`agentic-tool-spec-prefetch-dag`)

Wave 28 research lab investigating **speculative tool-call & RAG prefetching** over dynamic agentic execution DAGs with **rollback-safe Copy-on-Write KV-cache branching** and **Online Adaptive Conformal Inference (ACI) uncertainty gating**.

## Novel Algorithms & Baselines

1. **Novel Algorithm 1 — `CoW-KVBranch-Exact` (`kv_branch_cow.py`):** Reference-counted Copy-on-Write paged KV-cache branching supporting zero-copy prefix sharing across $K$ parallel speculative branches, atomic commit on speculation hit, and leak-free exact rollback (`0.000e+00` FP64 attention error) on miss.
2. **Novel Algorithm 2 — `Conformal-DAG-SpecPrefetch` (`conformal_dag_prefetch.py`):** Online Adaptive Conformal Inference (ACI) uncertainty gating combined with exact max-plus DAG critical-path slack filtering, expected net-utility gating, and a strict read-only tool purity invariant.
3. **Strong Baseline — `NonSpec-Parallel-DAG`:** Parallel DAG execution (LLMCompiler-style) without speculative tool/RAG prefetching.
4. **Falsified Dead Ends:**
   - **`Always-Speculate-AllBranches`** (Dead End 1): Eagerly speculates all read-only DAG nodes without conformal or critical-path gating.
   - **`Static-Confidence-NoConformal`** (Dead End 2): Fixed uncalibrated softmax threshold ($\hat{p} \ge 0.70$) tuned in-distribution.
   - **`Eager-DeepCopy-KVBranch` & `InPlace-KV-NoRollback`** (Dead End 3a/3b): Deep-copying prefix KV pages per branch vs unisolated in-place KV mutation.

## Headline Verified Results

- **Exact Rollback-Safe KV Branching (`CoW-KVBranch-Exact`):** `0.000e+00` FP64 attention max abs err on both rollback and commit under $\pm 12\sigma$ KV outliers, `0` leaked pages, `0` prefix page copies; **`33.0x` lower branch-extra KV memory** (`32` vs `1056` pages) and **`4.56x` lower total KV footprint** than `Eager-DeepCopy-KVBranch` at $L_p=4096, D=128, K=4$. `InPlace-KV-NoRollback` corrupts attention outputs by `1.941e-02`.
- **Non-Stationary 300-DAG Stream (150 In-Dist + 150 OOD Shift, $\alpha = 0.10$):**
  - `Conformal-DAG-SpecPrefetch`: **`1.286x`** speedup vs `NonSpec-Parallel-DAG` (`1115.0 ms` vs `1433.9 ms`), **`9.8%`** overall miss rate, **`8.8%`** OOD-shift miss rate ($\le \alpha = 10.0\%$), **`3.2%`** wasted tool cost, **`0`** non-critical wasted launches, **`0`** side-effect violations.
  - `Static-Confidence-NoConformal` (Dead End 2): OOD miss rate explodes **`4.40x`** to **`38.7%`** (`10.7%` wasted tool cost).
  - `Always-Speculate-AllBranches` (Dead End 1): OOD miss rate explodes **`5.32x`** to **`46.8%`**, wasting **`20.5%`** of tool API cost (`6.41x` more waste) and issuing **`600`** useless non-critical launches.
- **Formal Verification (`proofs.lean`):** 10 theorems machine-checked in pure Lean 4.36.0 core (`Init` only, `0 sorry`, `0` custom axioms).

## Reproduction

```bash
/usr/bin/lean agentic-tool-spec-prefetch-dag/proofs.lean
python3 agentic-tool-spec-prefetch-dag/verify.py
pytest -q agentic-tool-spec-prefetch-dag/
```
