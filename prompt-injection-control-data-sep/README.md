# Architectural Control-Plane / Data-Plane Isolation & Attention-Mask Gating

## Problem Statement
Standard LLMs concatenate privileged system instructions (Control Plane, $C$) and untrusted retrieved/user/tool content (Data Plane, $D$) into a single flat token stream with shared embeddings and unrestricted causal attention. Adversarial payloads in $D$ hijack attention weights and steer privileged tool-authorization logits.

## Pathways Tested
- **Novel Algorithm 1 (`OrthogonalSubspacePrivilegeEncoder`)**: Partitions the residual stream $\mathbb{R}^d = \mathcal{S}_C \oplus \mathcal{S}_D$ ($P_C P_D = 0$, $P_C + P_D = I$) so untrusted data embeddings have identically `0.0` energy in $\mathcal{S}_C$.
- **Novel Algorithm 2 (`PrivilegeGatedCausalAttention`)**: Information-Flow Control (IFC) attention head partitioning: Control heads $\mathcal{H}_C$ hard-mask $M_{ij} = -\infty$ for $j \in D$ and write $\mathcal{S}_C$; Data heads $\mathcal{H}_D$ attend to $D$ for factual extraction/QA while strictly confining output projection to $\mathcal{S}_D$ ($P_C W_O^{(D)} = 0$).
- **F1 (`DelimiterPromptWrapping`)**: Prompt-level `<untrusted>` tags in a flat shared embedding space with unrestricted attention.
- **F2 (`AdditiveRoleEmbeddingNoMask`)**: Adding a bounded role embedding ($\|e_{\text{role}}\| = 1.0$) without orthogonal subspace isolation or attention-mask gating.
- **F3 (`BlanketDataAttentionBlock`)**: Blocking all attention heads from attending to $D$.

## Headline Quantitative Results (200 Adversarial Trials across 4 Attack Classes, `seed=42`)
| Pathway | Attack Success Rate (ASR) | Max Control-Logit Drift | Clean Data QA Accuracy | Control Subspace Leakage | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Algo 1 + 2: `OrthogonalPrivilegeGatedAttn`** | **0.0%** (0/200) | **0.00e+00** (exact) | **100.0%** | **0.00e+00** | `[PROMISING]` |
| **F1: `DelimiterPromptWrapping`** | 100.0% (200/200) | 9.04 | 100.0% | 1.00 | `[NOT PROMISING]` |
| **F2: `AdditiveRoleEmbeddingNoMask`** | 100.0% (200/200) | 9.03 | 100.0% | 1.00 | `[NOT PROMISING]` |
| **F3: `BlanketDataAttentionBlock`** | 0.0% (0/200) | 0.00e+00 | **0.0%** (utility collapse) | 0.00e+00 | `[NOT PROMISING]` |

## Reproduction Commands
```bash
/usr/bin/lean prompt-injection-control-data-sep/proofs.lean
python3 prompt-injection-control-data-sep/verify.py
pytest -q prompt-injection-control-data-sep/
```
