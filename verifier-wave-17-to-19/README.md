# Independent Verification Suite: Waves 17–19 (`verifier-wave-17-to-19`)

**Wave 20 Cross-Cutting Independent Verifier** — Independently audits all **15 Wave 17–19 research labs** in `optimisation-overload`, verifies canonical v1 `claim.json` contracts, `knowledge/SCHEMA.md` ledgers, zero-ELF hygiene (filename-stripped), and live Lean 4.37.1 proof compilation, and documents proposed **Composition Stacks 18–20** & **Collision Guardrails C23–C26**.

## 1. Audited Scope & Headline Results

| Wave | Labs | Pass | Claims (`P / M / NP`) | Lean 4 Theorems | Graveyard Entries | Stray ELFs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wave 17** | 5 | **5/5** | 33 (`13 / 2 / 18`) | 43 | 20 | 0 |
| **Wave 18** | 5 | **5/5** | 31 (`12 / 0 / 19`) | 53 | 19 | 0 |
| **Wave 19** | 5 | **5/5** | 31 (`11 / 2 / 18`) | 42 | 18 | 0 |
| **Total (Waves 17–19)** | **15** | **15/15 (100%)** | **95 (`36 / 4 / 55`)** | **138** | **57** | **0** |

*Cumulative Lean 4.37.1 theorems across Waves 15–19:* **101** (Waves 15–16) + **138** (Waves 17–19) = **239** theorems (0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s).

### Per-Lab Audit Matrix (`wave_17_19_audit.json`)

| Wave | Lab | Status | Claims (`P/M/NP`) | Lean 4 Theorems | Graveyard | ELFs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| W17 | `fp8-fp4-attention-bwd-stability` | `PASS` | 6 (`1/1/4`) | 8 | 4 | 0 |
| W17 | `moe-dynamic-capacity-elastic-ep` | `PASS` | 8 (`4/0/4`) | 9 | 4 | 0 |
| W17 | `speculative-kv-cache-eviction` | `PASS` | 6 (`1/1/4`) | 9 | 4 | 0 |
| W17 | `ring-allreduce-optical-reconfig` | `PASS` | 7 (`3/0/4`) | 8 | 4 | 0 |
| W17 | `verifier-wave-15-to-16` | `PASS` | 6 (`4/0/2`) | 9 | 4 | 0 |
| W18 | `triton-cutlass-autotune-pareto` | `PASS` | 5 (`1/0/4`) | 8 | 4 | 0 |
| W18 | `cuda-graph-dynamic-shape-bucketing-optbucket` | `PASS` | 8 (`4/0/4`) | 13 | 4 | 0 |
| W18 | `zero-copy-prefix-radix-cache` | `PASS` | 6 (`2/0/4`) | 9 | 4 | 0 |
| W18 | `heterogeneous-gpu-pipeline-sched` | `PASS` | 8 (`4/0/4`) | 13 | 4 | 0 |
| W18 | `continuous-batching-preemption-opt` | `PASS` | 4 (`1/0/3`) | 10 | 3 | 0 |
| W19 | `dpo-grpo-memory-ref-free` | `PASS` | 5 (`2/0/3`) | 8 | 3 | 0 |
| W19 | `verifiable-process-reward-pruning` | `PASS` | 8 (`4/0/4`) | 8 | 4 | 0 |
| W19 | `self-speculative-layer-skipping` | `PASS` | 5 (`1/1/3`) | 8 | 3 | 0 |
| W19 | `diffusion-llm-parallel-decoding` | `PASS` | 6 (`2/0/4`) | 8 | 4 | 0 |
| W19 | `synthetic-curriculum-difficulty-sched` | `PASS` | 7 (`2/1/4`) | 10 | 4 | 0 |

## 2. Proposed Cross-Lab Composition Stacks 18–20 & Collision Guardrails C23–C26

- **Stack 18 — Multi-Tenant Speculative Long-Context KV Serving:** `SharedEvict-SpecKV` (`speculative-kv-cache-eviction`, 30.9x–117.9x KV HBM cut, 2.53x throughput at 256K, $J=1.000$) $\times$ `TenantGuard-RadixKV` (`zero-copy-prefix-radix-cache`, 74.9% compliant hit rate, 100.0% system-prompt survival, $P^*=32$) $\times$ `OptBucket-CUDAGraph` (`cuda-graph-dynamic-shape-bucketing-optbucket`, 1.40x–1.87x decode speedup, 0.90%–5.03% waste).
  - **Collision Guardrail C23 (`SharedEvict-SpecKV × TenantGuard-RadixKV`):** Uncoordinated KV eviction over shared radix prefix pages or coarse $P=256$ pages (32.3% internal fragmentation) shrinks effective KV budget below $B_{\text{crit}} = S + R + N$, dropping draft-target overlap to $J \le 0.293$ and system-prompt survival below 90% at `noisy_fraction >= 0.30`. **Guardrail:** lock $P^*=32$, pin `refcount > 0` radix blocks inside the target-authoritative protected set (`B >= S + R + N + P_radix`), and sync eviction logs atomically.
- **Stack 19 — Burst-Resilient Low-Latency Serving Engine:** `OptBucket-CUDAGraph` ($K=8\text{--}16$, 2048 MB pool) $\times$ `HybridPreempt-SLO` (`continuous-batching-preemption-opt`, exact $L^*=3000$ swap-vs-recompute crossover, 24.8x lower preemption overhead, -32.4% P95 TTFT, 0 HBM violations) $\times$ `SensSkip-KVSync` (`self-speculative-layer-skipping`, 1.65x at $B=1$, 0.0 GB extra weights) or `BlockDiff-EntRemask` (`diffusion-llm-parallel-decoding`, 7.76x vs Causal-AR at $L_p=2048$).
  - **Collision Guardrail C24 (`OptBucket-CUDAGraph × HybridPreempt-SLO`):** Unbounded per-shape CUDA Graph capture ($N \ge 17$ exceeds 4096 MB cap; $N=64$ allocates 16 GB OOM) collides on HBM with `HybridPreempt-SLO`'s active KV pool (`1536` blocks = 6.0 GiB slice). **Guardrail:** enforce `HBM_graphs + HBM_kv <= HBM_avail` with $K \le 16$ ($\le 4096\text{ MB}$), route $B > B_{\text{cross}} = 38$ to eager fallback, and align preemption resume batch sizes to captured bucket boundaries.
  - **Collision Guardrail C25 (`SensSkip-KVSync × BlockDiff-EntRemask`):** Skipping layers without verification KV backfill breaks target TVD $> 0.10$ at step 2; omitting entropy-gating or per-position remask caps causes 54.9% coherence violation or 46.67x step blowup (`3080` vs `66` steps); static skip depth inverts past $B^* = 78$ and $B_{\text{blk}} \le 4$ caps diffusion below EAGLE-3. **Guardrail:** restrict skipping to middle layers `{4..L-5}` with fused KV backfill on committed $B_{\text{blk}} = 64$ diffusion blocks, dynamic $d^*(B)$ for $B < 78$, and bounded entropy-gated remasking.
- **Stack 20 — Memory-Optimal Online GRPO / RLVR Post-Training:** `INT4Ref-LogProbCache` (`dpo-grpo-memory-ref-free`, 3.88x GRPO ref HBM cut: 140.00 GB $\to$ 36.09 GB, unlocking $B_{\max}=5$ vs BF16 OOM) $\times$ `VarMax-OnlineCurr` (`synthetic-curriculum-difficulty-sched`, 81.30% pass rate, +36.54 pp over Uniform-Random, 14% anti-forgetting anchor) $\times$ `verifiable-process-reward-pruning`.
  - **Collision Guardrail C26 (`INT4Ref-LogProbCache × VarMax-OnlineCurr`):** Dropping to INT2 ref (`qmax=1`) spikes log-prob MAE 5.2x (`1.0070 nats`) and sign-flips 2.8x; removing the KL reference anchor (`beta >= 0.50`) causes monotonic KL drift (`3.25..6.65`); setting `anchor_frac = 0.0` causes -8.9 pp Tier-0 catastrophic forgetting. **Guardrail:** enforce W4A16 ($g=128$) online reference + KL-clipping guard paired with `anchor_frac >= 0.14` and dynamic $G(p)$ frontier scheduling.

## 3. Machine-Checked Lean 4 Proofs (`proofs.lean`)

11 pure Lean 4.37.1 `Init` theorems (8 main + 3 helper; 0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`s):
- `audit_soundness_append`, `passed_count_additivity_and_bound`, `cumulative_lean_theorem_monotonicity`, `zero_elf_hygiene_invariant`, `claim_partition_conservation`, `guardrail_checked_composition_safety`, `stack_depth_capacity_bound`, and `wave_17_19_audit_certificate`.

## 4. Reproduction Commands

```bash
$HOME/.elan/bin/lean verifier-wave-17-to-19/proofs.lean
python3 verifier-wave-17-to-19/verify.py
python3 -m pytest verifier-wave-17-to-19/
```
