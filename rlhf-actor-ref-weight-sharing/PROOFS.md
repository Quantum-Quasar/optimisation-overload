# Mathematical Proofs: LoRA-Based Actor/Reference Model Weight Sharing in PPO/GRPO

## 1. Exact Weight Sharing Identity & VRAM Halving
Let the actor linear layer be parameterized by frozen base weights $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and low-rank LoRA adapters $A \in \mathbb{R}^{r \times d_{\text{in}}}, B \in \mathbb{R}^{d_{\text{out}} \times r}$:
$$W_{\text{actor}} = W_0 + \frac{\alpha}{r} B A, \qquad W_{\text{ref}} = W_0$$
Disabling the adapter (`scale = 0`) recovers $W_{\text{ref}} x = W_0 x$ identically (`zero_scale_adapter_exact_identity`), reducing total actor+reference weight VRAM from $2 M_{\text{base}}$ (`dual_copy_doubles_vram`) to $M_{\text{base}} + M_{\text{lora}}$. For $d = 4096, r = 16$, $2 d r < 0.01 d^2$ (`lora_param_fraction_under_one_pct`), guaranteeing $>47.5\%$ total weight VRAM savings (`vram_savings_exceeds_47pct`) and eliminating OOM on 70B-class models (`seventy_b_oom_avoidance`).

## 2. Merged-Cache Dual-Pass KL Exactness & FLOPs Halving
Because $W_{\text{actor}} x = W_0 x + \frac{\alpha}{r} B (A x)$, caching the shared base projection $h_0 = W_0 x$ once per microbatch yields both:
- Reference logits: $h_{\text{ref}} = h_0$
- Actor logits: $h_{\text{actor}} = h_0 + \frac{\alpha}{r} B (A x)$

This is algebraically identical to two independent forward passes (`<1e-13` FP64 logit and KL-divergence parity) while eliminating the entire second base-model GEMM (`merged_dualpass_saves_forward_flops`, `lora_gemm_strictly_smaller_than_base`), cutting actor+ref forward FLOPs by `~48–49%` without hitting the `>50x` PCIe Gen5 offload bandwidth wall (`pcie_bandwidth_wall_over_50x`).
