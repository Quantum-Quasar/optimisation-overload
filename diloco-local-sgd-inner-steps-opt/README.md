# `diloco-local-sgd-inner-steps-opt`

Optimal DiLoCo inner-step horizon $H^*$ and Nesterov outer-momentum tuning balancing WAN AllReduce synchronization overhead against multi-island quadratic model-drift divergence.

## Pathways Tested
- **Novel Algorithm 1 (`ClosedForm-HStar-WAN-Opt`)**: Analytical $H^* = \operatorname{round}(\sqrt{C_{\text{wan}} / (\lambda_{\text{drift}} t_{\text{step}})})$ minimizing wall-clock time-to-target-loss over 1–10 Gbps WANs.
- **Novel Algorithm 2 (`Adaptive-Nesterov-Outer-Momentum`)**: Pairs $H^*$ with tuned Nesterov outer momentum ($\mu = 0.9$) and late-stage drift damping, beating `ClosedForm-HStar-WAN-Opt` and all dead ends.
- **Dead End D1 (`Sync-DDP-H1-WAN`)**: Synchronous $H=1$ AllReduce every step (`>= 5x` slower, $>90\%$ WAN stall).
- **Dead End D2 (`Excessive-H-Drift-Collapse`)**: Excessive $H=2500$ causing quadratic drift collapse (`>= 2x` slower wall-clock convergence).
- **Dead End D3 (`Zero-Outer-Momentum-FedAvg`)**: $H^*$ with $\mu = 0$ plain FedAvg (`>= 1.5x` slower convergence).

## Reproduction
```bash
python3 diloco-local-sgd-inner-steps-opt/verify.py
pytest -q diloco-local-sgd-inner-steps-opt/
/usr/bin/lean diloco-local-sgd-inner-steps-opt/proofs.lean
```
