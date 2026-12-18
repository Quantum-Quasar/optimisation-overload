# `noniid-wan-diloco-byzantine/` — Breaking the $\tau \ge 2$ Divergence Wall in Geo-WAN DiLoCo Under Non-IID Skew, Regional Disconnects & Byzantine Workers

**Wave 15 (2027+ Frontier #5)** | **Audit Section:** `Sec 4.6.3` | **Status:** `VERIFIED`

Prior lab `diloco-demo-comms/` proved that `DC-StreamDiLoCo` hides `100.0%` of WAN communication at $\tau=1$ under IID data, but breaks down sharply at $\tau \ge 2$ full outer rounds (`+0.86–4.29` nats divergence), under non-IID island skew ($\ge 0.40$), and under Byzantine or corrupted outer pseudo-gradients.

This lab designs, proves (in `PROOFS.md` and 12 pure **Lean 4.36.0 core** theorems in `proofs.lean`), and empirically benchmarks two novel algorithms that stabilize geo-WAN training across $\tau \in \{1, 2, 3, 4\}$, non-IID skew `0.40–0.85`, `10%–25%` intermittent regional disconnects, and up to $f < n/3$ Byzantine workers.

---

## Novel Algorithms

1. **`ByzGuard-SCAFFOLD-DiLoCo`** (`algorithms.py`, `primitives.py`):
   - **Adaptive Staleness-Damped Outer Momentum & Trust-Region Delay Compensation (SD-TRDC):** Scales effective outer LR and Nesterov momentum by $1/(1+\tau)$ so accumulated stale gain $\frac{\tau}{\tau+1}\eta L < 1$ for all $\tau \ge 1$, and caps diagonal Fisher delay compensation at $0.30\|\Delta_m\|_2$.
   - **Byzantine-Robust SCAFFOLD Regional Control Variates:** Cancels regional non-IID drift $g_m - \gamma_{\text{cv}}(c_m - c_{\text{global}})$ while aggregating $c_{\text{global}}$ through the same Byzantine-robust operator so adversaries cannot poison the control variate.
   - **Hadamard-Rotated Blockwise INT4 + Exact Error Feedback (`WHT-INT4-EF`):** Orthonormal randomized Walsh-Hadamard rotation (`block_size=64`, FP64 parity `<1e-13`) spreads heavy-tailed outliers uniformly before INT4 quantization (`3.76x` vs. BF16, `752.9x` vs. `SyncDDP` at $H=200$) with zero dropped gradient mass.
   - **Coordinate-Wise $f$-Trimmed Mean (`TrimMean-f`) in WHT Space:** Certified honest convex-hull containment whenever $2f < k$ (and $3f < n$ tolerates up to $d \le f$ simultaneous disconnects).
   - **Staleness-Decayed Cached-Disconnect Resilience:** Retains missing regions' cached rotated updates ($e^{-0.20\,\text{age}}$ up to age 6) and control variates to prevent permanent distribution bias without blocking on disconnected regions.

2. **`GeoMed-Hadamard-DiLoCo`** (`algorithms.py`, `primitives.py`):
   - Shares the SD-TRDC + Robust SCAFFOLD + `WHT-INT4-EF` + Cached-Disconnect stack, replacing `TrimMean-f` with **Smoothed Weiszfeld $\ell_2$ Geometric Median** directly in orthonormal WHT space (preserving exact Euclidean distances via Parseval's identity). Excels against coordinated omnidirectional attacks (ALIE).

---

## Headline Empirical Results

### 1. High-Staleness Adversarial Sweep (8 Regions, `skew=0.75`, `15%` Disconnects, $f=2/8$ `100x` Sign-Flip)
*(Clean gold-standard `SyncDDP-8R` reference: `1.3262` nats global, `1.3940` nats worst-domain.)*

| Staleness $\tau$ | `ByzGuard-SCAFFOLD-DiLoCo` | `GeoMed-Hadamard-DiLoCo` | `DC-StreamDiLoCo` | `NaiveMean-Async` |
| :---: | :---: | :---: | :---: | :---: |
| **$\tau=1$** | **2.5219 nats** (`div=False`) | 2.6089 nats (`div=False`) | 50.0000 (`DIV`) | 50.0000 (`DIV`) |
| **$\tau=2$** | **2.5169 nats** (`div=False`) | 2.5895 nats (`div=False`) | 50.0000 (`DIV`) | 50.0000 (`DIV`) |
| **$\tau=3$** | **2.5375 nats** (`div=False`) | 2.5826 nats (`div=False`) | 50.0000 (`DIV`) | 50.0000 (`DIV`) |
| **$\tau=4$** | **2.5808 nats** (`div=False`) | 2.6276 nats (`div=False`) | 50.0000 (`DIV`) | 50.0000 (`DIV`) |

- **16-Region Scale (`tau=3`, `skew=0.75`, `20%` disconnects, $f=4/16$ `100x` sign-flip):** `GeoMed-Hadamard-DiLoCo` achieves **`2.4873` nats**, `ByzGuard-SCAFFOLD-DiLoCo` achieves **`2.5284` nats** (`worst=2.6441`), while `DC-StreamDiLoCo` diverges (`50.0000` nats).
- **ALIE Coordinated Attack (`n=8, f=2, tau=2, skew=0.60, 15%` disconnects):** `GeoMed-Hadamard-DiLoCo` reaches **`2.4627` nats**, beating `ByzGuard` (`2.5437` nats) by `-0.0810` nats while `DC-StreamDiLoCo` explodes to **`131.0894` nats**.

### 2. Falsified Dead Ends (`F1–F4`)

| ID | Dead End | Exact Failure Observation |
| :--- | :--- | :--- |
| **F1** | Naive arithmetic mean + single `100x` sign-flip worker (`tau=0`, IID) | Explodes to **`25,891.32` nats** (`div=True`) vs. **`1.4705` nats** for `ByzGuard`. |
| **F2** | Uncompensated $\tau \in \{3, 4\}$ `DC-StreamDiLoCo` (`skew=0.75`, `f=0`, `0%` disc) | Diverges to **`55.3940` nats** ($\tau=3$) and **`64.7200` nats** ($\tau=4$) vs. **`2.3786 / 2.4677` nats** for `ByzGuard`. |
| **F3** | Dropping slow/disconnected regions completely (`25%` asym disc, `skew=0.85`) | Permanent bias: worst-domain **`2.7365` nats** (spread `0.5270`) vs. **`2.6254` nats** (spread `0.3843`, `-27.1%`) for `ByzGuard`. |
| **F4** | Unrotated INT4 + coordinate-wise median (`+-12 sigma` outliers) | `+0.1678` nats worse end-to-end (`2.6847` vs. `2.5169`) and **`4.81x` higher aggregation MSE** (`0.011029` vs. `0.002295`). |

### 3. Geo-WAN 1G / 10G / 40G MFU Roofline (7B LLM, $H=200$, $G=4$, $\tau=2$)

| Topology | `SyncDDP` MFU | `ByzGuard` WAN Red. | `ByzGuard` WAN Hiding | `ByzGuard` Eff. MFU | Speedup vs. `SyncDDP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 8-Region 1G WAN (20% disc) | 0.20% | 752.9x | 100.0% | **51.80%** | **262.5x** |
| 8-Region 10G WAN (15% disc) | 1.86% | 752.9x | 100.0% | **51.80%** | **27.8x** |
| 16-Region 1G WAN (25% disc) | 0.18% | 752.9x | 100.0% | **51.74%** | **284.8x** |
| 16-Region 10G WAN (20% disc) | 1.66% | 752.9x | 100.0% | **51.74%** | **31.1x** |
| 16-Region 40G WAN (10% disc) | 5.72% | 752.9x | 100.0% | **51.74%** | **9.0x** |

---

## Reproduction Commands

```bash
# 1. Single-command verification contract (pytest + Lean 4.36.0 core, <25s CPU)
python3 noniid-wan-diloco-byzantine/verify.py

# 2. Machine-check all 12 pure Lean 4.36.0 core theorems directly
/usr/bin/lean noniid-wan-diloco-byzantine/proofs.lean

# 3. Run pytest suite directly
pytest -q noniid-wan-diloco-byzantine/tests/

# 4. Regenerate full benchmark JSON
python3 noniid-wan-diloco-byzantine/run_benchmarks.py
```
