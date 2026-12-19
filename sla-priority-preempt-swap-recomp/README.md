# Optimal Swap-vs-Recompute Preemption Policy under HBM KV Exhaustion

Closed-form per-request PCIe swap vs prefix-aware recompute crossover policy paired with SLA-priority-weighted victim selection and async DMA swap-in overlap.

## Pathways Tested
- **Novel 1 (`Crossover-SwapRecomp-Opt`)**: Chooses $\min(T_{\text{swap}}(L), T_{\text{recomp}}(L, L_{\text{hit}}))$ per preempted request; strictly beats `Always-Swap` by **> 15%** and `Always-Recompute` by **> 2.2x** (`< 1e-13` FP64 KV restoration parity).
- **Novel 2 (`SLA-Weighted-HybridEvict`)**: Minimizes `(sla_weight * effective_recovery_ms) / freed_pages` with async DMA swap-in overlap; achieves **0 P0 interactive evictions** and **> 10x lower SLA penalty** than `FCFS-Blind-Victim`.
- **Dead End D1 (`Always-Swap-PCIe`)**: Blindly swaps short and high-prefix-hit sequences over PCIe when suffix recompute is much faster.
- **Dead End D2 (`Always-Recompute-Drop`)**: Suffers quadratic prefill blowup (`> 2.2x` slower recovery) on 24k–32k low-hit contexts.
- **Dead End D3 (`FCFS-Blind-Victim`)**: Evicts latency-critical P0 interactive requests, incurring `> 10x` higher SLA penalty.

## Reproduction
```bash
/usr/bin/lean sla-priority-preempt-swap-recomp/proofs.lean
python3 sla-priority-preempt-swap-recomp/verify.py
pytest -q sla-priority-preempt-swap-recomp/
```
