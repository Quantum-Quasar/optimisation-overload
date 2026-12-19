# Lab: `batch-size-critical-noise-scale`

Online Gradient Noise Scale (GNS) dynamic critical-batch-size controllers that track growing $B_{\text{noise}}(t)$ at zero extra backward compute, maximizing tokens/sec and minimizing joint compute-time Pareto cost without crossing the sample-efficiency cliff.

## Pathways Tested
- **Strong Baseline:** `Fixed-MidBatch-256` (tuned hindsight fixed batch size $B=256$).
- **Novel Algorithm 1:** `Online-GNS-CritBatch-Controller` — Unbiased two-scale split-batch GNS estimator + EMA ($\beta=0.85$) + power-of-2 hysteresis controller tracking $B(t) \approx \hat{B}_{\text{noise}}(t)$.
- **Novel Algorithm 2:** `Pareto-Cost-GNS-Controller` — Closed-form compute-and-time Pareto knee controller $B^*(t) = \sqrt{(t_{\text{comm}}/t_{\text{comp}})\hat{B}_{\text{noise}}(t)}$.
- **Falsified Dead Ends:** `MegaBatch-Past-Cliff` ($B=2048$, F1), `TinyBatch-Starved-Throughput` ($B=16$, F2), and `Unsmoothed-SingleStep-GNS` (F3).

## Headline Quantitative Results (`dim=128`, `target_loss=0.04`, `seed=42`)

| Pathway | Verdict | Steps | Total Examples | Wall Time (s) | Throughput (Ex/s) | Pareto Cost | Switches |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fixed-MidBatch-256` | Baseline | `20` | `5,120` | `0.4448` | `11,510.8` | `7,344.0` | `0` |
| `Online-GNS-CritBatch-Controller` (Algo 1) | `PROMISING` | **`17`** | **`2,528`** (`-50.6%`) | **`0.3051`** (`1.46x`) | `8,285.3` | **`4,053.6`** (`-44.8%`) | `3` |
| `Pareto-Cost-GNS-Controller` (Algo 2) | `PROMISING` | **`14`** | **`2,720`** (`-46.9%`) | **`0.2768`** (`1.61x`) | `9,826.6` | **`4,104.0`** (`-44.1%`) | `2` |
| `MegaBatch-Past-Cliff` (F1) | `NOT_PROMISING` | `9` | `18,432` (`7.29x` waste) | `0.8453` | `21,805.8` | `22,658.4` | `0` |
| `TinyBatch-Starved-Throughput` (F2) | `NOT_PROMISING` | `218` | `3,488` | `2.7555` (`9.03x` slower) | `1,265.8` | `17,265.6` | `0` |
| `Unsmoothed-SingleStep-GNS` (F3) | `NOT_PROMISING` | `17` | `9,184` (`3.63x` waste) | `0.5714` | `16,073.9` | `12,040.8` | `11` |

## Reproduction Commands
```bash
/usr/bin/lean batch-size-critical-noise-scale/proofs.lean
python3 batch-size-critical-noise-scale/verify.py
pytest -q batch-size-critical-noise-scale/
```
