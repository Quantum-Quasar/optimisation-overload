# Lab: `warmup-stable-decay-wsd-schedule`

Optimal Warmup-Stable-Decay (WSD) learning-rate checkpoint-branching schedules maximizing compute reuse across 4 geometric downstream horizons ($T \in \{200, 400, 800, 1600\}$ steps) while **beating** independent Cosine schedules on final loss.

## Pathways Tested
- **Strong Baseline:** `Independent-Cosine-Per-Horizon` (4 fresh Cosine runs, `3000` steps, 0% reuse).
- **Novel Algorithm 1:** `WSD-SqrtDecay-Branch` — Shared stable trunk + 20% $1-\sqrt{\tau}$ cooldown tails (`1880` steps, **37.33% saved**).
- **Novel Algorithm 2:** `WSD-EMA-Hybrid-Cooldown` — Shared stable trunk + 15% $1-\sqrt{\tau}$ cooldown + Polyak EMA weight averaging (`1810` steps, **39.67% saved**).
- **Falsified Dead Ends:** `Constant-LR-NoDecay` (F1), `UltraShort-Decay-Cliff` ($\alpha=0.01$, F2), and `Cosine-Rewarm-Continuation` (F3).

## Headline Quantitative Results ($T \in \{200, 400, 800, 1600\}$, `dim=256`, `seed=42`)

| Pathway | Verdict | Total Compute | Compute Saved | Mean Loss Ratio vs Cosine | Loss @ $T=1600$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Independent-Cosine-Per-Horizon` | Baseline | `3000` | `0.00%` | `1.0000` | `0.001862` |
| `WSD-SqrtDecay-Branch` (Algo 1) | `PROMISING` | **`1880`** | **`37.33%`** | **`0.9302`** (`-7.0%`) | `0.001958` |
| `WSD-EMA-Hybrid-Cooldown` (Algo 2) | `PROMISING` | **`1810`** | **`39.67%`** | **`0.8934`** (`-10.7%`) | `0.002114` |
| `Constant-LR-NoDecay` (F1) | `NOT_PROMISING` | `1600` | `46.67%` | `1.8250` (`+82.5%`) | `0.006258` |
| `UltraShort-Decay-Cliff` (F2) | `NOT_PROMISING` | `1614` | `46.20%` | `1.3829` (`+38.3%`) | `0.003972` |
| `Cosine-Rewarm-Continuation` (F3) | `NOT_PROMISING` | `1600` | `46.67%` | `1.0642` (`+6.4%`) | `0.002048` |

## Reproduction Commands
```bash
/usr/bin/lean warmup-stable-decay-wsd-schedule/proofs.lean
python3 warmup-stable-decay-wsd-schedule/verify.py
pytest -q warmup-stable-decay-wsd-schedule/
```
