# `byzantine-geo-wan-diloco`: Byzantine- & Heterogeneity-Resilient Geo-WAN Training Beyond $\tau = 1$

**Audit v2 Frontier #5 (Wave 15 / Loop 1 of 12)** — Breaks the $\tau \ge 2$ staleness divergence wall, the non-IID skew $\ge 0.40$ failure mode, the Byzantine worker corruption wall ($f/n \le 0.40$), and 20% intermittent regional-disconnect stalls observed in `diloco-demo-comms` (`DC-StreamDiLoCo` Loop 2).

## Problem Statement

In `diloco-demo-comms` (Loop 2), `DC-StreamDiLoCo` achieved 100% WAN hiding at $\tau \le 1$ on IID islands, but hit two sharp failure walls:
1. **Staleness Wall ($\tau \ge 2$ full outer rounds):** Diagonal Fisher EMA delay compensation + outer Nesterov momentum overshoots the contraction boundary once curvature drifts over $\ge 2$ outer rounds.
2. **Non-IID Skew Wall ($\text{skew} \ge 0.40$):** Residual local-merge amplifies inter-island client drift; meanwhile, naive **Coordinate-Wise Median** fails under high non-IID skew by discarding minority-domain islands (30% of workers).
3. **Byzantine & Disconnect Fragility:** Mean-based outer aggregation (`SyncDDP`, `DC-StreamDiLoCo`, unweighted async) diverges catastrophically under $f/n \ge 0.25$ Byzantine workers (`sign_flip`, `scaled_attack`, `label_flip`), and blocking barriers stall under 20% intermittent regional disconnects.

## Novel Algorithm: `ByzGuard-DelayDiLoCo`

`ByzGuard-DelayDiLoCo` composes five verified mechanisms into a single outer-loop step:
1. **Staleness-Aware Step-Size Damping:** $\eta(\tau) = \frac{\eta_0}{1 + \alpha \tau}$, guaranteeing contraction stability $\eta(\tau) L \le 2$ across arbitrary staleness $\tau \in \{1, 2, 4, 8\}$ (machine-checked in `proofs.lean`).
2. **Synchronized SCAFFOLD Option-I Outer Control Variates:** Each active worker $i$ estimates $c_i \approx \nabla F_i(\theta^{(t-\tau)})$ from step 0 of its local round (avoiding Option-II curvature-attenuation bias on high-curvature minority domains), and applies drift correction $(c - c_i)$ during all $H$ local steps. The global control variate $c$ is aggregated strictly over reputation-gated workers with $\le 1$ tail trim so minority-domain control variates are never discarded.
3. **Sybil-Immune Trimmed-Mean Anchor + Norm Clipping:** Active pseudo-gradients are clipped at $2\times$ median norm (neutralizing `scaled_attack`) and anchored against coordinate-wise trimmed mean $g_{\text{ref}} = \text{TrimMean}_k(\{\Delta_i\})$ with $k \ge f_{\text{active}}$ — immune to tight Byzantine sybil clusters under high non-IID dispersion.
4. **Cosine-Similarity EMA Reputation Gating & Quarantine:** After a 3-round SCAFFOLD warmup (and guarded above the gradient noise floor $\|g_{\text{ref}}\| > 0.08$), each worker's EMA reputation decays on strongly adversarial cosine similarity ($\cos(\Delta_i, g_{\text{ref}}) < -0.35$). Workers dropping below $r_{\min} = 0.25$ are quarantined before anchor and norm computation.
5. **Geometric-Median / Trimmed-Mean Hybrid Aggregation + Non-Blocking Quorum:** Aggregates reputation-gated updates as $0.80 \cdot \text{TrimMean}_k + 0.20 \cdot \text{GeoMed}$ over the active (non-disconnected) quorum, preserving minority-domain averages while trimming surviving corrupt tails.

## Headline Quantitative Results (Deterministic Seed = 42, $n=20, d=48, H=10, 80$ rounds)

### 1. Staleness Sweep (IID, $f=0$) — Final Global Excess Loss $F(\theta) - F(\theta^*)$
| Staleness $\tau$ | `DC-StreamDiLoCo` | `Unweighted Async` | `Coord-Median` | **`ByzGuard-DelayDiLoCo`** |
| :--- | :--- | :--- | :--- | :--- |
| $\tau = 1$ | `0.0000` | `0.0000` | `0.0000` | **`0.0000`** |
| $\tau = 2$ | `5.1068` (breaks) | `0.0146` | `0.0000` | **`0.0000`** |
| $\tau = 4$ | `52.4491` (breaks) | `2.81e6` (`DIV`) | `0.0002` | **`0.0002`** |
| $\tau = 8$ | `74.1504` (breaks) | `1.23e8` (`DIV`) | `0.0069` | **`0.0069`** |

### 2. Non-IID Skew Sweep ($\tau = 1, f = 0$) — Global Loss (Minority-Domain $L_2$ Error)
| Skew $s$ | `DC-StreamDiLoCo` | `Coord-Median` | `Unweighted Async` | **`ByzGuard-DelayDiLoCo`** |
| :--- | :--- | :--- | :--- | :--- |
| `0.0` | `0.0000` (`0.002`) | `0.0000` (`0.001`) | `0.0000` (`0.001`) | **`0.0000` (`0.001`)** |
| `0.4` | `0.1870` (`0.270`) | `0.2668` (`0.329`) | `0.0096` (`0.088`) | **`0.0000` (`0.001`)** |
| `0.6` | `0.6303` (`0.571`) | `0.5743` (`0.461`) | `0.0536` (`0.205`) | **`0.0000` (`0.001`)** |
| `0.7` | `0.9724` (`0.712`) | `0.7626` (`0.508`) | `0.0982` (`0.271`) | **`0.0000` (`0.001`)** |

### 3. Byzantine Sweep ($\tau = 2, \text{skew}=0.4$, `sign_flip`)
| $f/n$ | `SyncDDP` | `DC-StreamDiLoCo` | `Coord-Median` | `Unweighted Async` | **`ByzGuard-DelayDiLoCo`** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.10` | `2.5304` | `79.6248` | `0.7390` | `0.0069` | **`0.0162`** |
| `0.25` | `1235.9` (`DIV`) | `4.38e9` (`DIV`) | `3.7645` | `1.68e9` (`DIV`) | **`0.1286`** |
| `0.40` | `6.84e6` (`DIV`) | `4.59e9` (`DIV`) | `25.0540` | `4.59e9` (`DIV`) | **`0.0263`** |
| `0.51` | `4.59e9` (`DIV`) | `2.75e8` (`DIV`) | `4.59e9` (`DIV`) | `4.59e9` (`DIV`) | **`4.59e9` (`DIV` — Impossibility Cliff)** |

### 4. Combined Adversarial Stress ($\tau = 4, \text{skew}=0.6, f/n=0.25$, 20% Regional Disconnects)
| Attack | `DC-StreamDiLoCo` | `Coord-Median` | `Unweighted Async` | **`ByzGuard-DelayDiLoCo`** |
| :--- | :--- | :--- | :--- | :--- |
| `sign_flip` | `4.39e9` (`DIV`) | `26.47` (`min=4.43`) | `2.06e8` (`DIV`) | **`0.1182` (`min=0.18`, `repB=0.22`, `repH=1.00`)** |
| `scaled_attack` | `4.39e9` (`DIV`) | `27.57` (`min=4.43`) | `4.39e9` (`DIV`) | **`0.1182` (`min=0.18`, `repB=0.22`, `repH=1.00`)** |
| `label_flip` | `3.35e9` (`DIV`) | `22.97` (`min=4.33`) | `4.68e6` (`DIV`) | **`0.2525` (`min=0.29`, `repB=0.22`, `repH=0.95`)** |

### 5. Component Ablations at Combined Stress (`sign_flip`)
- **Full `ByzGuard-DelayDiLoCo`**: `0.1182` (`min_err=0.175`, `div=False`)
- **No Staleness Damping**: `8,744.24` (`div=True` — catastrophic divergence)
- **No SCAFFOLD Control Variates**: `0.1573` (`min_err=0.268` — `+33%` loss, `+53%` minority error)
- **No Reputation Gating**: `2.3356` (`min_err=0.725` — `19.8×` worse loss, `4.1×` worse minority error)

### 6. Geo-WAN Wall-Clock Model (7B LLM, 1 Gbps Intercontinental Bottleneck, 180 ms RTT, 20% Disconnects)
- `SyncDDP`: `909,220 s` (`0.1%` WAN hiding, `0.1%` eff MFU, `1.00×`)
- `DC-StreamDiLoCo` ($\tau=1$ cap): `4,607.2 s` (`22.3%` WAN hiding, `21.7%` eff MFU, `197.35×`)
- **`ByzGuard-DelayDiLoCo` ($\tau=4$, INT8)**: **`1,492.2 s`** (`89.1%` WAN hiding, `67.0%` eff MFU, **`609.32×` vs. SyncDDP**, **`3.09×` faster than `DC-StreamDiLoCo`**)
- **`ByzGuard-DelayDiLoCo` ($\tau=4$, INT4)**: **`1,005.0 s`** (**`100.0%` WAN hiding**, **`99.5%` eff MFU**)

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

11 pure Lean 4 core (`Init`-only, 0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s) theorems covering:
- Byzantine quorum strict honest majority (`byzantine_quorum_honest_majority`), impossibility cliff at $2f \ge n$ (`byzantine_impossibility_cliff`), and quorum intersection (`byzantine_quorum_overlap`).
- Trimmed-mean breakdown bound & interior order-statistic enclosure (`trimmed_mean_breakdown_bound`, `trimmed_mean_interior_enclosure`).
- Staleness-damped step-size monotonicity & $L$-smooth contraction stability (`staleness_damping_monotone`, `staleness_damping_strict_monotone`, `staleness_damping_stability_bound`).
- SCAFFOLD outer control-variate exact drift cancellation (`scaffold_drift_exact_cancellation`).
- Multi-round WAN bandwidth hiding condition & $\tau$-monotonicity (`wan_bandwidth_hiding_multi_round`, `wan_hiding_capacity_monotone_in_tau`).

## Reproduction Commands

```bash
python3 byzantine-geo-wan-diloco/verify.py
python3 -m pytest byzantine-geo-wan-diloco/
$HOME/.elan/bin/lean byzantine-geo-wan-diloco/proofs.lean
```
