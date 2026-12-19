# Ledger: Top-$k$ + Tail-Bucket Sparse Teacher-Logit Distillation
- **Directory:** `distillation-logit-topk-sparsity/`
- **Audit Section(s):** Wave 40 — Sparse Teacher-Logit Distillation & HBM/Comm Bandwidth Reduction
- **Verification Contract:** `python3 distillation-logit-topk-sparsity/verify.py` (`PASS`)
- **Last Updated:** Wave 40 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Adaptive-TopK-TailBucket-KL`** | `[PROMISING]` | **736.26x** HBM/comm reduction (`16.81 GB` $\to$ `22.83 MB`/step, $\bar{k}=57.4$) and **5.69x** lower high-entropy KL than F3 (`2.198` $\to$ `0.386`) | Exact mass conservation (`2.22e-16`) + certified KL bound | Entropy-adaptive $k_t$ keeps $p_{\text{tail}} \le \tau_{\text{tail}}$ with finite uniform tail support |
| **Algo 2: `Dual-Tail-Packed-INT8-Logits`** | `[PROMISING]` | **971.64x** HBM/comm reduction (`16.81 GB` $\to$ `17.30 MB`/step at $k=64$) and **2.92x** tighter high-entropy tail KL vs single-tail (`0.833` $\to$ `0.285`) | Exact dual-tail mass conservation (`2.22e-16`) | 2-bucket near/far tail shrinks dispersion width ($k_2-k \ll V-k$); 24b-ID+8b-logit packs into 4B |
| **F1: Dense Full-Vocab BF16 Logits** | `[NOT PROMISING]` | `256,512 B/tok` (`16.81 GB`/64K-token step at $V=128{,}256$), **736x–972x** bandwidth tax | Exact reference | Linear $2V$ HBM & NVLink/RDMA wall at frontier vocabularies |
| **F2: Zero-Tail Renormalized Top-$k$** | `[NOT PROMISING]` | $D_{\text{KL}}(p \| \tilde{p}) = +\infty$ whenever $p_{\text{tail}} > 0$; `7.44%` TVD and `1.080x` top-$k$ inflation | Exact | Zero probability on tail breaks absolute continuity and biases student over-confidence |
| **F3: Fixed Static Tiny $k=8$** | `[NOT PROMISING]` | High-entropy KL explodes to `2.198` (**5.69x** worse than Algo 1) | Exact | Static small $k$ fails on flat/branching Zipfian tokens ($\alpha \le 1.3$) |

## Reusable Verified Primitives (For Other Problems)
- **`CertifiedTailBucketKLBound`**: Exact mass-conserving uniform tail-bucket KL divergence and tight certified upper bound $D_{\text{KL}}(p\|\tilde{p}) \le p_{\text{tail}}\ln\frac{(V-k)p_{(k)}}{p_{\text{tail}}} \le p_{\text{tail}}\ln(V-k)$. Lives in `distillation-logit-topk-sparsity/simulator.py` (`topk_tail_bucket_kl`, `adaptive_topk_select`) and `proofs.lean` (`tail_bucket_mass_conservation`, `tail_max_element_dominates_average`).
- **`DualTailPacked4ByteCodec`**: Near/far 2-bucket tail partition ($k < r \le k_2$, $r > k_2$) paired with 4-byte packed (24-bit vocab ID + 8-bit logit) wire format achieving `971.64x` compression at $V=128{,}256, k=64$. Lives in `simulator.py` (`dual_tail_bucket_kl`, `bytes_per_token_model`) and `proofs.lean` (`dual_tail_partition_mass_conservation`, `dense_vs_packed_4byte_over_900x`, `packed_24bit_vocab_addressable`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Dense full-vocabulary BF16/FP16 teacher-logit transfer across NVLink/RDMA and HBM.
  - **`breaks_at`:** $V \ge 65{,}536$ at 64K tokens/step: at $V = 128{,}256$, transfers `16.81 GB/step` (`736x–972x` higher than sparse tail-bucket distillation).
  - **`salvage`:** Useful only for small-vocabulary ($V \le 4{,}096$) classification or on-chip fused teacher-student co-location with zero network hop.
  - **`closeness`:** Requires $V \le 2{,}048$ or $>100\times$ interconnect bandwidth expansion to be non-bottlenecked.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Renormalized top-$k$ teacher probabilities with zero mass outside $S_k$.
  - **`breaks_at`:** Any teacher distribution with $p_{\text{tail}} > 0$: $D_{\text{KL}}(p \| \tilde{p}) = +\infty$ immediately, with `7.44%` TVD and `1.080x` top-$k$ probability inflation at $k=64$ on medium-entropy tokens.
  - **`salvage`:** Top-$k$ indices and values are exact once paired with a single 4-byte scalar tail bucket $p_{\text{tail}} / (V - k)$.
  - **`closeness`:** Exact only when teacher support is strictly $\le k$ ($p_{\text{tail}} = 0$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Fixed static tiny $k = 8$ sparse truncation across all tokens.
  - **`breaks_at`:** High-entropy branching tokens (Zipf $\alpha \le 1.3$): tail KL explodes to `2.198` (`5.69x` worse than `Adaptive-TopK-TailBucket-KL`).
  - **`salvage`:** $k = 8$ is sufficient on peaked factual/syntax tokens ($\alpha \ge 2.2$) when selected dynamically by an adaptive tail-mass threshold $\tau_{\text{tail}}$.
  - **`closeness`:** Viable only for near-deterministic greedy/low-temperature teachers ($T \le 0.2$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `Dual-Tail-Packed-INT8-Logits` with online student softmax chunking so neither teacher nor student ever materializes a dense `(B*T, V)` FP32 logit tensor in HBM.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 40 (Top-$k$ + Tail-Bucket Sparse Logit Distillation):** `[Empirical Note — Promising]` `Adaptive-TopK-TailBucket-KL` cuts $V=128{,}256$ teacher-student HBM/comm bandwidth by `736.26x` (`16.81 GB` $\to$ `22.83 MB`/64K-token step) while cutting high-entropy KL `5.69x` vs static $k=8$; `Dual-Tail-Packed-INT8-Logits` reaches `971.64x` compression at $k=64$ and tightens high-entropy tail KL `2.92x` vs single-tail with exact `2.22e-16` mass conservation (`distillation-logit-topk-sparsity/`, 10 Lean 4.36.0 theorems).
