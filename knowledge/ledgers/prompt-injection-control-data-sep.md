# Ledger: Architectural Control-Plane / Data-Plane Isolation & Attention-Mask Gating
- **Directory:** `prompt-injection-control-data-sep/`
- **Audit Section(s):** Wave 50 — AI Security & Provable Prompt-Injection Resistance
- **Verification Contract:** `python3 prompt-injection-control-data-sep/verify.py` (`PASS`)
- **Last Updated:** Wave 50 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `OrthogonalSubspacePrivilegeEncoder`** | `[PROMISING]` | **0.00e+00** control-subspace embedding leakage across 200 attacks & `1e6` adversarial norms | Exact algebraic orthogonality | Direct-sum partition $\mathbb{R}^d = \mathcal{S}_C \oplus \mathcal{S}_D$ guarantees $P_C e_{\text{data}} = 0$ identically |
| **Algo 2: `PrivilegeGatedCausalAttention`** | `[PROMISING]` | **0.0%** ASR (0/200), **0.00e+00** max control-logit drift, **100.0%** clean data QA accuracy | Exact non-interference | Control heads hard-mask $D$ ($M_{ij}=-\infty$) while data heads read $D$ and project strictly into $\mathcal{S}_D$ ($P_C W_O^{(D)} = 0$) |
| **F1: `DelimiterPromptWrapping`** | `[NOT PROMISING]` | **100.0%** ASR (200/200), `9.04` max control-logit drift | Fails security | Flat token concatenation admits delimiter spoofing and unrestricted attention hijacking |
| **F2: `AdditiveRoleEmbeddingNoMask`** | `[NOT PROMISING]` | **100.0%** ASR (200/200), `9.03` max control-logit drift | Fails security | Any bounded additive role margin $R$ is overwhelmed by adversarial payload norm $\ge C + R + 1$ |
| **F3: `BlanketDataAttentionBlock`** | `[NOT PROMISING]` | **0.0%** ASR but **0.0%** clean data QA accuracy | Fails utility | Blocking all heads from $D$ severs legitimate data-plane extraction/QA information flow |

## Reusable Verified Primitives (For Other Problems)
- **`OrthogonalControlDataPartition`**: Direct-sum residual-stream projection operators $(P_C, P_D)$ (`OrthogonalSubspacePrivilegeEncoder` in `prompt-injection-control-data-sep/simulator.py`, Lean 4 `ctrl_proj_annihilates_data`, `orthogonal_ctrl_data_zero_dot`, `direct_sum_decomposition`).
- **`IFCHeadPartitionedAttention`**: Dual-head privilege-masked attention kernel with exact non-interference (`PrivilegeGatedCausalAttention`, Lean 4 `noninterference_zero_ctrl_drift`, `data_head_preserves_utility`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** F1 — Wrapping untrusted retrieved text in prompt-level XML/markdown delimiter tags (`<untrusted>...</untrusted>`) with standard unrestricted attention.
  - **`breaks_at`:** Any untrusted payload containing closing delimiters or high-affinity instruction tokens (100.0% ASR, 9.04 control-logit drift; Lean 4 `delimiter_spoofing_flat_collision`).
  - **`salvage`:** Delimiters remain useful as human-readable audit formatting when paired with architectural IFC masking.
  - **`closeness`:** Never provably secure without hard architectural attention masking.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Adding a bounded role/segment embedding $e_{\text{role}}$ to untrusted tokens without orthogonal subspace isolation or attention-mask gating.
  - **`breaks_at`:** Adversarial payload norm $\|e_{\text{adv}}\| > \|e_{\text{ctrl}}\| + \|e_{\text{role}}\|$ (100.0% ASR, 9.03 control-logit drift; Lean 4 `additive_role_overwhelmed_by_payload`).
  - **`salvage`:** Segment embeddings can serve as a soft auxiliary feature *inside* $\mathcal{S}_D$ to distinguish multiple untrusted data sources.
  - **`closeness`:** Only resists low-norm benign noise; breaks immediately against optimization-based adversarial suffixes.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Blocking all attention heads from attending to untrusted data tokens $D$.
  - **`breaks_at`:** Any task requiring extraction, summarization, or QA over untrusted retrieved data (clean QA accuracy collapses to 0.0%).
  - **`salvage`:** Hard data masking is the exact right primitive for the *control-only* head subset $\mathcal{H}_C$, provided separate data heads $\mathcal{H}_D$ write exclusively to $\mathcal{S}_D$.
  - **`closeness`:** Only usable for pure system-prompt-only generation with no retrieved context.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `PrivilegeGatedCausalAttention` across multi-layer MLP/LayerNorm blocks using block-diagonal MLP projections preserving $\mathcal{S}_C \perp \mathcal{S}_D$.
- [ ] Compose with deterministic capability-token verification for data-dependent tool arguments (e.g., parameterized SQL/API calls).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (Architectural Prompt-Injection Isolation):** `[Empirical Note — Promising]` `OrthogonalSubspacePrivilegeEncoder` + `PrivilegeGatedCausalAttention` achieves provable `0.0%` ASR and `0.00e+00` control-logit drift across 200 adversarial prompt-injection episodes while preserving `100.0%` clean data-plane QA utility (`prompt-injection-control-data-sep/`, 10 Lean 4.36.0 theorems).
