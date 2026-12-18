# Multi-Agent Routing, Cascades, Conformal Deferral & MoA Ensembles (`Audit Sec 4.13`)

Deterministic, mathematically grounded evaluation harness comparing **Pre-Generation Routers (RouteLLM)**, **Post-Generation Confidence Cascades (FrugalGPT / Chow's Reject Option)**, **Hybrid Router+Cascades**, **Conformal / PAC Risk-Controlled Deferral**, and **Mixture-of-Agents (MoA) Ensembles** across realistic model tiers (`8B $0.10/1M`, `70B $0.80/1M`, `Frontier 400B+ $10.00/1M`, plus `3B`/`120B` extended tiers for multi-hop cascade testing) and heterogeneous query distributions (`Easy / Medium / Hard / Adversarial-OOD`).

## Quickstart & Verification

```bash
python3 verify.py && python3 -m pytest -q
```

Runs deterministically in `~2.1s` (9/9 `pytest` checks + full exactness & dead-end verification suite, exit 0).

## Module Layout

- `models.py` — Serving-tier pricing/TTFT/decode latency profiles (with log-normal queueing jitter), lightweight MF vs. heavyweight 70B LLM router profiles, and deterministic multi-tier workload generator (`Easy`, `Medium`, `Hard`, `Adversarial-OOD`).
- `theory.py` — Exact analytical primitives:
  - Neyman-Pearson / Lagrange optimal pre-generation routing (`solve_lagrange_2tier_budget`, `lagrange_multitier_selection`).
  - Exact Cascade vs. Pre-Router Value-of-Information (VoI) vs. Sunk-Cost decomposition and closed-form Gaussian call-option crossover ratio $r^* = (c_W / c_S)^*$.
  - Split Conformal Risk Control (`conformal_risk_control_threshold`) and fixed-sequence Clopper-Pearson PAC Learn-Then-Test (`pac_ltt_deferral_threshold`).
  - 48-node Gauss-Hermite exact Gaussian-copula integral for $K$ correlated MoA proposers + sycophantic aggregator (`moa_exact_analytical_accuracy`), plus exact aggregator input-token inflation ($L_{\text{in}} + K L_{\text{out}} + 40$).
- `algorithms.py` — Executable evaluators for Single-Model baselines, Pre-Generation Routers, $M$-tier Confidence Cascades, 3-way Hybrid Router+Cascades, Conformal Deferral, and MoA Ensembles.
- `sweeps.py` — Pareto frontier, VoI crossover, 80-split Conformal/OOD, MoA correlation/sycophancy, and 4-dead-end falsification benchmarks.
- `verify.py` — End-to-end deterministic verification contract.
- `tests/test_routing_cascades.py` — Unit and mathematical invariant tests.

## Key Verified Results

| Policy / Regime | Accuracy | Cost / 1K Queries | Cost vs. Frontier | p99 Latency | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Single Small-8B | `0.6936` | `$0.085` | `100.0×` cheaper | `3.67 s` | Baseline |
| Single Mid-70B | `0.8506` | `$0.681` | `12.5×` cheaper | `8.03 s` | Baseline |
| Single Frontier-400B | `0.9455` | `$8.511` | `1.00×` | `16.44 s` | Baseline |
| **Calibrated 3-Tier Cascade (`8B→70B→400B`)** | **`0.9454`** | **`$1.441`** | **`5.91×` cheaper** | `20.60 s` | `[PROMISING]` (cost-optimal) |
| **Hybrid Pre-Router + 2T Cascade (`8B→400B`)** | **`0.9444`** | **`$3.084`** | **`2.76×` cheaper** | **`16.62 s`** (`15.93 s` matched) | `[PROMISING]` (latency-SLO optimal) |
| **Split Conformal Risk Control ($\alpha=0.05$)** | `E[R]=0.0494` | — | **`3.99×` cheaper** | — | `[PROMISING]` (distribution-free bound) |
| **PAC Learn-Then-Test ($\alpha=0.05, \delta=0.05$)** | `98.75%` pass | — | **`3.81×` cheaper** | — | `[PROMISING]` (finite-sample PAC) |
| **Lagrange 3-Tier Pre-Router** | `0.9375` | `$5.032` | `1.69×` cheaper | **`15.00 s`** | `[MIXED]` (wins when $c_W/c_S > 0.45$ or tight p99) |
| **Uncorrelated MoA on Hard ($K=5\times 70\text{B}$ + 400B, $\rho=0$)** | **`0.9240`** (`+6.38 pp`) | — | `2.90×` *more* | `25.05 s` | `[MIXED]` (Hard-only & $\rho < 0.497$) |
| Uncalibrated OOD Self-Confidence (`ECE_OOD=0.797`) | `R=0.087–0.173` | — | Breaks $\alpha=0.05$ by `1.7–3.5×` | — | `[NOT PROMISING]` |
| Heavyweight 70B LLM-as-a-Router (short prompts) | — | `$0.292` router alone | **`24.32×`** 8B cost | **`2.12×`** 8B latency | `[NOT PROMISING]` |
| Correlated MoA ($\rho=0.85$) / Sycophantic Agg / Easy-Med MoA | `0.747` (`-11.3 pp`) / `0.617` | — | `2.90×–4.92×` *more* | `24.86 s` | `[NOT PROMISING]` |
| Multi-Hop $>3$-Tier Cascades (`4T` / `5T`) | `0.950–0.958` | `$1.19–$1.51` | — | **`22.42 s` / `27.50 s`** (breaches `18s` SLO) | `[NOT PROMISING]` |
