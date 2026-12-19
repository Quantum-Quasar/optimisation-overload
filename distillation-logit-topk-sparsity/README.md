# Top-$k$ + Tail-Bucket Sparse Teacher-Logit Distillation

At frontier LLM vocabulary sizes ($V = 128{,}256$), dense BF16 teacher-logit transfer consumes `256.5 KB/token` (`16.81 GB` per 64K-token step), bottlenecking NVLink/RDMA and HBM bandwidth. Naive zero-tail top-$k$ truncation causes infinite KL divergence and probability over-confidence, while static tiny $k=8$ explodes on high-entropy tokens.

## Pathways Tested

| Pathway | Verdict | Headline Result |
| :--- | :--- | :--- |
| **Algo 1: `Adaptive-TopK-TailBucket-KL`** | `[PROMISING]` | Average $\bar{k}=57.4$ cuts bandwidth **736.26x** (`16.81 GB` $\to$ `22.83 MB`/step) with exact mass conservation (`2.22e-16`) and **5.69x** lower high-entropy KL than F3 |
| **Algo 2: `Dual-Tail-Packed-INT8-Logits`** | `[PROMISING]` | Cuts bandwidth **971.64x** (`16.81 GB` $\to$ `17.30 MB`/step at $k=64$) while tightening high-entropy tail KL by **2.92x** vs single-tail (`0.833` $\to$ `0.285`) |
| **F1: Dense Full-Vocab BF16 Logits** | `[NOT PROMISING]` | Consumes `256,512 B/tok` (`16.81 GB`/step), **736x–972x** more HBM/comm traffic than sparse tail-bucket distillation |
| **F2: Zero-Tail Renormalized Top-$k$** | `[NOT PROMISING]` | $D_{\text{KL}}(p \| \tilde{p}) = +\infty$ whenever $p_{\text{tail}} > 0$; inflates top-$k$ probs by `1.080x` (`TVD = 7.44%`) |
| **F3: Static Tiny $k = 8$ Truncation** | `[NOT PROMISING]` | High-entropy token KL explodes to `2.198` (**5.69x** worse than Algo 1) |

## Reproduction

```bash
/usr/bin/lean distillation-logit-topk-sparsity/proofs.lean
python3 distillation-logit-topk-sparsity/verify.py
pytest -q distillation-logit-topk-sparsity/
```
