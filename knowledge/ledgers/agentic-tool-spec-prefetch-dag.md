# Ledger: Speculative Tool-Call & RAG Prefetching over Dynamic Agentic Execution DAGs
- **Directory:** `agentic-tool-spec-prefetch-dag/`
- **Audit Section(s):** `Section 4.13` (Wave 28)
- **Verification Contract:** `python3 agentic-tool-spec-prefetch-dag/verify.py` (`PASS`)
- **Last Updated:** Wave 28 Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Alg 1: `CoW-KVBranch-Exact`** | `[PROMISING]` | `0.000e+00` FP64 attention max abs err on rollback & commit ($\pm 12\sigma$ outliers); `0` leaked pages; `0` prefix copies; `33.0x` lower extra KV memory (`32` vs `1056` pages) & `4.56x` lower total KV footprint at $L_p=4096, D=128, K=4$ | **Yes** (bit-exact FP64, Lean 4 Theorems 1–3) | Reference-counted Copy-on-Write paged KV tables isolate speculative tool/RAG tokens without copying immutable prefix pages. |
| **Novel Alg 2: `Conformal-DAG-SpecPrefetch`** | `[PROMISING]` | `1.286x` mean DAG makespan speedup vs `NonSpec-Parallel-DAG` (`1115.0ms` vs `1433.9ms`); holds overall miss rate to `9.8%` & OOD-shift miss rate to `8.8%` ($\le \alpha=10.0\%$); only `3.2%` wasted tool cost, `0` non-critical launches, `0` side-effect violations | **Yes** (exact read-only purity + distribution-free ACI, Lean 4 Theorems 4–10) | Online ACI adapts $q_t$ automatically under overconfident OOD shifts while critical-path slack filtering eliminates zero-gain speculations. |
| **Strong Baseline: `NonSpec-Parallel-DAG`** | `[MIXED]` | `1433.9ms` mean makespan (`1542.2ms` p99), `0.0%` wasted tool cost, `0` side-effect violations | **Yes** | Exploits static DAG parallelism cleanly, but pays full serial `LLM + Tool/RAG` latency on every critical-path node. |
| **Dead End 1: `Always-Speculate-AllBranches`** | `[NOT PROMISING]` | Overall miss rate `33.7%`, OOD miss rate explodes `5.32x` to `46.8%`, wasting `20.5%` of total tool API cost (`6.41x` more waste) and issuing `600` non-critical launches with `0ms` makespan gain | **Yes** (read-only) | Ignoring uncertainty and DAG slack burns API/RAG quota on ambiguous queries and non-critical branches (Lean Theorem 5). |
| **Dead End 2: `Static-Confidence-NoConformal`** | `[NOT PROMISING]` | Under OOD distribution shift, empirical miss rate explodes `4.40x` to `38.7%` (`3.87x` above $\alpha=10\%$ budget), wasting `10.7%` of total tool cost (`3.34x` more waste) | **Yes** (read-only) | Fixed in-distribution softmax thresholds fail whenever OOD inputs induce overconfident predictor probabilities. |
| **Dead End 3: `Eager-DeepCopy-KVBranch` & `InPlace-KV-NoRollback`** | `[NOT PROMISING]` | Deep-copy wastes `33.0x` extra KV pages (`1056` vs `32` at $L_p=4096, D=128, K=4$); in-place mutation corrupts attention output by `1.941e-02` on speculation miss | **No** (InPlace corrupts exact attention) | Deep copy scales as $O(K L_p)$ hitting HBM OOM (Lean Theorem 3); in-place writes pollute trunk KV states on rollback. |

## Reusable Verified Primitives (For Other Problems)
- **`CoWKVBranchPool` (`agentic-tool-spec-prefetch-dag/kv_branch_cow.py`, Lean Theorems 1–3):** Reference-counted Copy-on-Write paged KV-cache branching with atomic commit/rollback (`0.000e+00` FP64 attention error, `0` leaks, `0` prefix page copies).
- **`OnlineACICriticalPathGate` (`agentic-tool-spec-prefetch-dag/conformal_dag_prefetch.py`, Lean Theorems 4–10):** Distribution-free Online ACI uncertainty gate ($q_{t+1} = q_t + \gamma(\alpha - e_t)$) coupled with max-plus DAG critical-path slack filtering and read-only tool purity enforcement.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Always-Speculate-AllBranches` — eagerly prefetching candidate tool/RAG calls on every read-only DAG node without conformal uncertainty gating or critical-path slack filtering.
  - **`breaks_at`:** Non-stationary agentic DAGs with non-critical side branches and OOD shift (`shift_at = 150`); OOD rollback miss rate hits `46.8%`, wasted tool API spend hits `20.5%` (`6.41x` higher than `Conformal-DAG-SpecPrefetch`), and `600` non-critical launches produce `0 ms` makespan gain (Lean Theorem 5).
  - **`salvage`:** Overlapping tool/RAG latency with LLM decode remains highly profitable (`1.286x` speedup) once restricted to critical-path read-only nodes passing the Online ACI gate.
  - **`closeness`:** Only viable when tool calls are free (`c_tool = 0`), rollback is zero-cost, and predictor accuracy exceeds `90%` uniformly across all DAG nodes.

- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-Confidence-NoConformal` — gating speculative prefetching with a fixed in-distribution softmax threshold ($\hat{p} \ge 0.70$).
  - **`breaks_at`:** Abrupt OOD calibration shift where ambiguous queries emit overconfident scores ($\hat{p} \in [0.72, 0.85]$ at $44\%$ true hit rate); empirical OOD miss rate jumps to `38.7%` (`3.87x` above the $\alpha = 10\%$ budget) and wasted tool cost triples to `10.7%`.
  - **`salvage`:** Raw softmax scores remain a strong nonconformity ranking signal $s_v = 1 - \hat{p}_v$ once calibrated dynamically via Online ACI updates (Lean Theorems 7–8).
  - **`closeness`:** Holds target miss rate only under strictly stationary i.i.d. workloads with zero calibration drift.

- **`kind`:** `hardware_wall`
  - **`strategy`:** `Eager-DeepCopy-KVBranch` (duplicating all prefix KV pages per speculative branch) and `InPlace-KV-NoRollback` (mutating trunk KV pages directly).
  - **`breaks_at`:** Long agentic prefixes ($L_p = 4096, D = 128, K = 4$): eager deep copy wastes `33.0x` more branch-extra KV pages (`1056` vs `32`, Lean Theorem 3), while in-place mutation without rollback corrupts exact FP64 attention by `1.941e-02` on the very first misprediction.
  - **`salvage`:** Paged KV blocks (`page_size = 16`) with reference-counted CoW sharing (`CoW-KVBranch-Exact`) eliminate both the memory wall and attention corruption simultaneously.
  - **`closeness`:** Deep copy is tolerable only at tiny prefix lengths ($L_p \le 64, K = 1$); in-place mutation is never safe whenever speculation miss probability $> 0$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Conformal-DAG-SpecPrefetch` to **multi-candidate conformal prediction sets** (launching top-$k \in \{1, 2\}$ parallel CoW branches when a single candidate fails the gate but the top-2 set satisfies coverage $1 - \alpha$).
- [ ] Compose `CoW-KVBranch-Exact` with FP8/INT4 paged KV-cache quantization to scale speculative branch fanout $K \ge 8$ on million-token agentic sessions.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.13:** `[Empirical Note — Promising]` Pairing reference-counted Copy-on-Write paged KV-cache branching (`CoW-KVBranch-Exact`, `0.000e+00` FP64 attention parity on rollback/commit, `0` leaks, `33.0x` lower extra KV memory) with Online ACI conformal uncertainty gating and DAG critical-path filtering (`Conformal-DAG-SpecPrefetch`) achieves `1.286x` mean DAG makespan speedup over parallel non-speculative DAGs while holding OOD rollback miss rate to `8.8%` ($\le \alpha=10\%$), `3.2%` wasted tool cost, and `0` side-effect violations (`agentic-tool-spec-prefetch-dag/`, 10 Lean 4.36.0 core theorems).
- **Section 4.13:** `[Empirical Note — Not Promising / Falsified]` Three agentic speculative prefetching pitfalls are falsified: (1) always-speculating all read-only branches suffers `46.8%` OOD miss rate, `20.5%` wasted tool cost, and `600` zero-gain non-critical launches; (2) static uncalibrated confidence thresholds (`p >= 0.70`) collapse to `38.7%` OOD miss rate (`3.87x` above budget); (3) eager deep-copy KV branching wastes `33.0x` extra KV memory while in-place KV mutation corrupts attention outputs by `1.941e-02` (`knowledge/ledgers/agentic-tool-spec-prefetch-dag.md`).
