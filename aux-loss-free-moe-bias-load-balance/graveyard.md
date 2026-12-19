# Graveyard: Rejected & Failed MoE Load-Balancing Designs

Every rejected design below was implemented and evaluated in `sim.py` across `E ∈ {64, 128, 256}` experts (`top_k = 4`, hardware capacity factor `CF = 1.25`, deterministic Zipfian multi-domain token streams).

---

## 1. `[NOT PROMISING]` Unbalanced Routing (`no_balance`, `alpha = 0`, `gamma = 0`)
- **Design**: Pure LM gradient on router weights `W_r` with neither auxiliary loss nor dynamic bias updates.
- **Failure Mode (`breaks_at`)**: Severe rich-get-richer expert collapse on Zipfian token distributions (`p_c ∝ (c+1)^(-1.15)`). A handful of hot experts absorb massive token spikes while most experts starve, causing catastrophic token dropping under `CF = 1.25` hardware buffers (`MaxVio` explodes linearly with `E`).
- **Verified Quantitative Evidence**:
  - `E = 64`: `MaxVio = 6.459`, `Drop = 49.78%`, `Cap_loss = 3.5012` (vs `AuxFree-BiasMoE` **`1.2270`**, `+185%` worse).
  - `E = 128`: `MaxVio = 12.766`, `Drop = 57.14%`, `Cap_loss = 4.6425` (vs **`1.3517`**, `+243%` worse).
  - `E = 256`: `MaxVio = 24.816`, `Drop = 59.89%`, `Cap_loss = 6.5398` (vs **`1.8987`**, `+244%` worse).

---

## 2. `[NOT PROMISING]` Weak Switch/GShard Auxiliary Loss (`aux_0.01`, `alpha = 0.01`)
- **Design**: Differentiable Switch/GShard auxiliary load-balancing loss $\mathcal{L}_{\text{aux}} = \alpha E \sum_i f_i P_i$ with small coefficient `alpha = 0.01`.
- **Failure Mode (`breaks_at`)**: Too weak to overcome Zipfian domain skew (`MaxVio = 2.18..3.25`, `Drop = 17.5%..22.2%`), yet still injects opposing gradients directly into router weights (`GradCos = -0.216` to `-0.286`), suffering the worst of both worlds: poor load balance **and** gradient conflict.
- **Verified Quantitative Evidence**:
  - `E = 64`: `Cap_loss = 2.2890`, `MaxVio = 2.184`, `Drop = 22.24%`, `GradCos = -0.216`.
  - `E = 128`: `Cap_loss = 2.7263`, `MaxVio = 3.253`, `Drop = 20.34%`, `GradCos = -0.286`.
  - `E = 256`: `Cap_loss = 2.7966`, `MaxVio = 2.966`, `Drop = 17.52%`, `GradCos = -0.238`.

---

## 3. `[NOT PROMISING]` Heavy Switch/GShard Auxiliary Loss (`aux_0.10`, `alpha = 0.10`)
- **Design**: Increasing the Switch/GShard auxiliary loss coefficient `10x` to `alpha = 0.10` to force acceptable load balance (`MaxVio < 0.90`, `Drop ~ 3.0%..3.5%`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorems 2–3: `zero_gradient_interference_identity` and `aux_loss_gradient_conflict_reversal`): pushing `alpha` high enough to tame Zipfian load imbalance directly fights the LM gradient (`GradCos < 0`), systematically degrading both unconstrained `LM_loss` and capacity-constrained `Cap_loss` relative to `AuxFree-BiasMoE`.
- **Verified Quantitative Evidence**:
  - `E = 64`: `LM_loss = 1.3024` (`+12.6%` worse than `AuxFree` `1.1569`), `Cap_loss = 1.4695` (`+19.8%` worse than `1.2270`).
  - `E = 128`: `LM_loss = 1.4440` (`+13.8%` worse than `AuxFree` `1.2687`), `Cap_loss = 1.6561` (`+22.5%` worse than `1.3517`).
  - `E = 256`: `LM_loss = 1.9645` (`+11.4%` worse than `AuxFree` `1.7642`), `Cap_loss = 2.0877` (`+10.0%` worse than `1.8987`).

---

## 4. `[NOT PROMISING]` Naive Large-Gamma Bias Updates (`large_gamma`, `gamma = 0.35`)
- **Design**: Decoupled sign-bias updates $b_i \leftarrow b_i + \gamma \operatorname{sign}(\bar{c} - c_i)$ with an aggressive step size `gamma = 0.35` (`~23x` larger than `AuxFree-BiasMoE`'s `0.015`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorem 7: `large_gamma_overshoot_oscillation_cliff`): whenever `gamma` exceeds the remaining routing-bias gap `b_i - b_j`, every step overshoots past zero into a strictly larger imbalance of opposite sign. The router enters violent limit-cycle oscillation where entire token cohorts ping-pong between experts every step, preventing expert weights `V_e` from specializing and blowing up both `MaxVio` and token drops.
- **Verified Quantitative Evidence**:
  - `E = 64`: `LM_loss = 3.3035`, `Cap_loss = 4.9544`, `MaxVio = 7.537`, `Drop = 62.96%`.
  - `E = 128`: `LM_loss = 2.6089`, `Cap_loss = 5.3729`, `MaxVio = 12.906`, `Drop = 63.08%`.
  - `E = 256`: `LM_loss = 4.1816`, `Cap_loss = 7.8490`, `MaxVio = 20.159`, `Drop = 70.84%`.
