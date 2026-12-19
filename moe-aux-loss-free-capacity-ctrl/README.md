# PI Feedback Bias Controller for Auxiliary-Loss-Free MoE Routing (`moe-aux-loss-free-capacity-ctrl`)

Replaces gradient-interfering auxiliary load-balancing losses with a discrete-time Proportional-Integral (PI) feedback bias controller (and an anti-windup damped variant) that guarantees bounded expert overload under sudden sustained distribution shifts with exact zero auxiliary-loss gradient interference.

## Pathways Tested
- **Novel Alg 1 (`AuxLossFree-PI-BiasCtrl`):** Discrete-time PI bias on top-`k` selection scores — `0.0` aux-loss gradient interference, `<= 1.30x` steady-state overload under sustained shift.
- **Novel Alg 2 (`AntiWindup-Damped-PI-BiasCtrl`):** Conditional-integration anti-windup + derivative damping + slew-rate clamp — `0.0` aux grad, `<= 1.30x` steady-state overload, `0` dead experts, fast settling (`<= 15` steps).
- **Dead End D1 (`Static-AuxLoss-GradientInterference`):** Injects nonzero router gradient interference (`> 0.05`) while still suffering `>= 1.50x` steady-state overload.
- **Dead End D2 (`Proportional-Only-NoIntegral-Bias`):** Suffers permanent steady-state offset (`>= 2.20x` overload) under sustained domain shift.
- **Dead End D3 (`Uncontrolled-Greedy-TopK`):** Catastrophic expert collapse (`>= 3.50x` overload).

## Reproduction
```bash
python3 moe-aux-loss-free-capacity-ctrl/verify.py
/usr/bin/lean moe-aux-loss-free-capacity-ctrl/proofs.lean
pytest -q moe-aux-loss-free-capacity-ctrl/
```
