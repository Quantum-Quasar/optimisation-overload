# LoRA-Based Actor/Reference Model Weight Sharing in PPO/GRPO to Halve Reference VRAM

## Problem Statement
Online RLHF algorithms (PPO, GRPO) require a frozen reference policy $\pi_{\text{ref}}$ to compute the KL divergence penalty $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$. Holding a separate full BF16 copy of $\pi_{\text{ref}}$ in GPU HBM doubles weight VRAM ($2 M_{\text{base}}$), causing OOM on 8B–70B models, whereas offloading $\pi_{\text{ref}}$ to CPU DRAM stalls training behind the PCIe bandwidth wall.

## Pathways Tested
- **Novel Algorithm 1 (`LoRA-ZeroCopy-Ref-Share`):** Shares frozen base $W_0$ in HBM and evaluates $\pi_{\text{ref}}$ via `adapter_scale = 0`. Cuts total actor+ref weight VRAM by `~49%` with `<1e-13` FP64 KL-divergence parity and zero OOM.
- **Novel Algorithm 2 (`Merged-Cache-DualPass-KL`):** Computes $h_0 = x W_0^T$ once per microbatch and reuses $h_0$ for both $\pi_{\text{ref}}$ and $\pi_{\text{actor}} = h_0 + \frac{\alpha}{r}(x A^T) B^T$. Cuts weight VRAM by `~49%` AND cuts actor+ref forward FLOPs by `>48%` with `<1e-13` FP64 KL parity.
- **Dead End D1 (`Dual-Full-Weight-Copy-Ref`):** Two full BF16 weight copies in HBM; triggers OOM across all tested memory-constrained hardware budgets.
- **Dead End D2 (`CPU-Offload-Ref-PCIe`):** Streams $W_{\text{ref}}$ over PCIe Gen5 (`64 GB/s`) every step; incurs `>10x` reference latency stall vs Alg 2.
- **Dead End D3 (`No-Ref-DropKL-Policy`):** Drops reference model and KL penalty ($\beta = 0$); suffers severe KL drift / reward hacking (`exact_kl_parity = False`).

## Reproduction
```bash
python3 rlhf-actor-ref-weight-sharing/verify.py
/usr/bin/lean rlhf-actor-ref-weight-sharing/proofs.lean
pytest -q rlhf-actor-ref-weight-sharing/
```
