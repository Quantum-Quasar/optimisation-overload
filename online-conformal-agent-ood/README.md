# `online-conformal-agent-ood` — Risk-Controlled Multi-Agent Tool & Cascade Graphs Under Non-Stationary OOD Drift

**Wave 16 (Extension Loop 2/5 — 2027+ Frontier #8)**

Prior labs (`multi-agent-routing-cascades/`, `e2e-agentic-rag-stack-sim/`) relied on static offline `Split-CRC`, which assumes exchangeability and breaks down silently under abrupt or gradual OOD query distribution shift in production multi-agent pipelines.

This lab designs, formally proves (8 pure Lean 4.36.0 core theorems), and empirically benchmarks two novel online risk-control algorithms—**`OnlineCRC-KKT-Agent`** and **`Discounted-AdaCRC-KKT`**—coupling bounded telescoping Online Conformal Risk Control with dynamic convex KKT stage error-budget re-allocation across a 3-stage pipeline (**Hybrid Retrieval + SemCache + 8B/70B/400B Cascade**).

## Key Findings

- **Novel Algorithm 1 (`OnlineCRC-KKT-Agent`):** Couples lower-clamped telescoping Online CRC ($\lambda_{t+1} = \max(0, \lambda_t + \gamma(L_t - \alpha))$ with safe-mode absorption at $\lambda_{\text{safe}}=1$) and online EWMA dynamic KKT stage error-budget re-allocation. Holds long-run risk **`0.0535–0.0565`** ($\le$ exact deterministic bound `0.05976` for $T=2000, \alpha=0.05$) across all 4 non-stationary streams while cutting cost **`-18.2% to -33.1%`** vs. `Naive ACI (No KKT)` and **`3.42×–6.43×`** vs. `Always-400B Fallback` (`$8.666/1K`).
- **Novel Algorithm 2 (`Discounted-AdaCRC-KKT`):** Uses a strictly $\mathcal{F}_{t-1}$-predictable shift-gated adaptive step-size $\gamma_t \in [0.030, 0.120]$ and discounted EWMA stage quantiles ($\delta \in \{0.992, 0.960\}$) coupled to dynamic KKT allocation. Cuts peak 200-step rolling risk **`-9.5% to -26.9%`** vs. fixed-$\gamma$ `OnlineCRC-KKT-Agent` (`0.0900–0.1000` vs. `0.1050–0.1350`) and tightens long-run risk (`0.0470–0.0540`) while still beating `Naive ACI (No KKT)` on cost across all 4 streams (`-5.2% to -7.0%`).
- **4 Falsified Dead Ends:**
  1. **Static Offline `Split-CRC`:** Risk explodes to **`0.0890–0.1135`** (`Peak200 = 0.2050–0.2600`, up to `5.2×` $\alpha$).
  2. **Tiny $\gamma = 0.0005$:** Fails to track abrupt/bursty shifts (`>=1,053`-step recovery lag), suffering **`0.0880–0.1145`** risk (`Peak200 = 0.1850–0.2300`).
  3. **Excessive $\gamma = 0.35$:** Threshold oscillation explodes **`8.4×–9.4×`** (`0.0293–0.0328` vs. `0.0034–0.0035`), blowing up cost **`+44.6% to +62.5%`** vs. `OnlineCRC-KKT-Agent`.
  4. **Uncoupled Per-Stage ACI:** Violates end-to-end union-bound risk by **`2.59×–2.87×`** (`0.1295–0.1435` vs. $\alpha = 0.05$), matching the Lean-proved 3-stage inflation $1 - (1 - 0.05)^3 = 14.2625\%$.

## Headline Results Across 4 Non-Stationary Streams ($T=2000$, $\alpha=0.05$, `seed=20261218`)

| Stream | Method | Mean Risk | Peak200 Risk | Cost ($/1K) | Osc (`|Δλ|`) | 400B % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `abrupt_shift` | **`OnlineCRC-KKT-Agent`** | **0.0565** | 0.1300 | **2.377** | 0.0035 | 23.2% |
| `abrupt_shift` | **`Discounted-AdaCRC-KKT`** | **0.0530** | **0.0950** | 2.756 | 0.0057 | 27.5% |
| `abrupt_shift` | `Naive ACI (No KKT)` | 0.0565 | 0.1000 | 2.906 | 0.0035 | 29.1% |
| `abrupt_shift` | `Split-CRC (Static)` *(DE1)* | 0.1135 | 0.2350 | 0.193 | 0.0000 | 0.2% |
| `abrupt_shift` | `Always-400B Fallback` | 0.0000 | 0.0000 | 8.666 | 0.0000 | 100.0% |
| `gradual_drift` | **`OnlineCRC-KKT-Agent`** | **0.0555** | 0.1050 | **2.465** | 0.0035 | 24.2% |
| `gradual_drift` | **`Discounted-AdaCRC-KKT`** | **0.0540** | **0.0950** | 3.048 | 0.0050 | 30.7% |
| `gradual_drift` | `Naive ACI (No KKT)` | 0.0560 | 0.0800 | 3.279 | 0.0035 | 33.3% |
| `gradual_drift` | `Split-CRC (Static)` *(DE1)* | 0.1135 | 0.2150 | 0.192 | 0.0000 | 0.2% |
| `bursty_ood` | **`OnlineCRC-KKT-Agent`** | **0.0550** | 0.1350 | **1.348** | 0.0035 | 12.3% |
| `bursty_ood` | **`Discounted-AdaCRC-KKT`** | **0.0475** | **0.1000** | 1.879 | 0.0056 | 18.6% |
| `bursty_ood` | `Naive ACI (No KKT)` | 0.0540 | 0.1250 | 2.016 | 0.0035 | 19.8% |
| `bursty_ood` | `Split-CRC (Static)` *(DE1)* | 0.0890 | 0.2600 | 0.166 | 0.0000 | 0.1% |
| `periodic_diurnal` | **`OnlineCRC-KKT-Agent`** | **0.0535** | 0.1050 | **2.535** | 0.0034 | 24.5% |
| `periodic_diurnal` | **`Discounted-AdaCRC-KKT`** | **0.0470** | **0.0900** | 3.320 | 0.0054 | 33.6% |
| `periodic_diurnal` | `Naive ACI (No KKT)` | 0.0530 | 0.1100 | 3.530 | 0.0034 | 35.9% |
| `periodic_diurnal` | `Split-CRC (Static)` *(DE1)* | 0.1125 | 0.2050 | 0.180 | 0.0000 | 0.1% |

## Files

- `simulator.py` — 3-stage non-stationary pipeline & 4 OOD drift streams grounded in verified pricing.
- `algorithms.py` — `OnlineCRC-KKT-Agent`, `Discounted-AdaCRC-KKT`, `solve_kkt_stage_budgets`, baselines, and dead ends.
- `benchmark.py` — Full 4-stream evaluation & summary printer.
- `proofs.lean` — 8 machine-checked pure Lean 4.36.0 core theorems (`Init` only, 0 `sorry`, 0 axioms).
- `PROOFS.md` — Formal derivations, theorems, and Lean 4 mapping.
- `verify.py` — Deterministic verification contract (`<6s` CPU, includes Lean check).
- `tests/test_online_crc.py` — Unit, KKT-parity, adversarial-invariance, and dead-end tests.
- `claim.json` — Canonical v1 verification contract.

## Reproduction

```bash
/usr/bin/lean online-conformal-agent-ood/proofs.lean
python3 online-conformal-agent-ood/verify.py
pytest -q online-conformal-agent-ood/tests
```
