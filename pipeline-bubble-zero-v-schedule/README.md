# `pipeline-bubble-zero-v-schedule/` — Interleaved V-Shaped Zero-Bubble Pipeline Schedule (ZB-V)

## Problem Statement
Standard 1F1B pipeline parallelism (`F1`) suffers both $18\%$–$19\%$ pipeline bubbles and a severe $P:1$ activation-memory imbalance (stage 0 OOMs while stage $P-1$ sits underutilized). Rigid static zero-bubble schedules (`F2`) eliminate healthy bubbles via $B/W$ splitting, but remain memory-asymmetric and collapse to $>27\%$ bubble under a $30\%$ single-stage cluster straggler.

## Tested Pathways
- **A1 (Novel — PROMISING):** `ZB-V-Symmetric-Memory` — Interleaved V-shaped 2-chunk schedule with $B/W$ splitting achieving **exact 1.00x activation-memory symmetry**, **2.00x peak memory reduction** vs 1F1B, and **0.1%–0.3% healthy bubble**.
- **A2 (Novel — PROMISING):** `ZB-V-Elastic-W-Steal` — Adds dynamic $W$-slack absorption + V-fold peer microbatch stealing to absorb a $30\%$ single-stage straggler down to **8.2%–8.3% bubble** (**1.27x** faster than rigid F2, **1.38x** faster than F1) with 0 gradient staleness.
- **F1 (Falsified — NOT PROMISING):** `Standard-1F1B` — `17.9%–19.0%` healthy bubble (`32.9%–33.4%` under straggler) and `8.0x–16.0x` stage memory imbalance.
- **F2 (Falsified — NOT PROMISING):** `Rigid-ZB-Static` — Asymmetric memory (`P:1`) and rigid barrier ripple inflating bubble to `27.5%–27.8%` under a $30\%$ straggler.

## Headline Quantitative Results
| Regime | F1 1F1B (makespan / bub / mem ratio) | F2 Rigid ZB (makespan / bub) | A1 ZB-V Sym (makespan / bub / mem ratio) | A2 ZB-V Steal (makespan / bub) | A2 vs F1 | A2 vs F2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $P=8, M=32$, Healthy | 117.00 / 17.9% / 8.00x | 99.50 / 3.5% | **96.25 / 0.3% / 1.00x** | **96.25 / 0.3%** | **1.22x** | 1.03x |
| $P=8, M=32$, 30% Strag | 143.10 / 32.9% / 8.00x | 132.50 / 27.5% | 125.05 / 23.2% / 1.00x | **104.65 / 8.3%** | **1.37x** | **1.27x** |
| $P=16, M=64$, Healthy | 237.00 / 19.0% / 16.00x | 199.50 / 3.8% | **192.25 / 0.1% / 1.00x** | **192.25 / 0.1%** | **1.23x** | 1.04x |
| $P=16, M=64$, 30% Strag | 288.30 / 33.4% / 16.00x | 266.10 / 27.8% | 249.85 / 23.2% / 1.00x | **209.05 / 8.2%** | **1.38x** | **1.27x** |

- **Exactness:** Synchronous gradient accumulation parity `5.33e-15` max abs diff (`2.45e-16` relL2); exact work conservation across all $2P$ chunks $\times M$ microbatches.
- **Formal Proofs:** 9 theorems verified in pure Lean 4.36.0 (`proofs.lean`, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean pipeline-bubble-zero-v-schedule/proofs.lean
python3 pipeline-bubble-zero-v-schedule/verify.py
pytest -q pipeline-bubble-zero-v-schedule/
```
