# Graveyard: Rejected Naive MoE Capacity Allocations

All failure modes below are deterministically reproduced by `sim.py` (`seed=42`, fixed active budget `A = E_s + k = 8`, `Active Params = 150.99M`, `Active FLOPs = 1.237 TFLOP/layer/rank`) and asserted in `verify.py` and `test_shareroute_opt.py`.

---

## 1. `[NOT PROMISING]` Pure Routed MoE (`E_s = 0, k = 8`, 0% Shared)
- **Idea:** Allocate 100% of the active expert budget to top-`k` routed experts (`E_s = 0`) to maximize conditional routing flexibility.
- **Why it breaks (`breaks_at`):** Every routed expert in the `N_r = 64` pool must independently re-learn and duplicate the shared common-knowledge subspace (`common_rank = 12`) from `1/8` as many tokens, creating massive inter-expert weight redundancy (`RedCos = 0.5760`) and higher generalization variance (`MSE = 0.17813`). Simultaneously, 100% of active expert activations traverse the cross-node All-to-All fabric (`512.0 MB`, `1.000x`) with zero local shared compute available to overlap communication (`0.000 ms` overlap hidden).
- **Verified quantitative failure:**
  - `A2A = 512.0 MB` (`+33.3%` higher traffic vs `ShareRoute-CapOpt`'s `384.0 MB`).
  - `Wall = 6.104 ms` (`+33.3%` slower vs `ShareRoute-CapOpt`'s `4.578 ms`).
  - `RedCos = 0.5760` (`5.28x` higher inter-expert redundancy vs `0.1091`).
  - `MSE = 0.17813` (strictly worse than `ShareRoute-CapOpt`'s `0.17585`).

---

## 2. `[NOT PROMISING]` Over-Shared MoE (`E_s = 6, k = 2`, 75% Shared > 50%)
- **Idea:** Push shared expert capacity past `50%` of the active budget (`E_s = 6, k = 2`) to aggressively slash All-to-All communication (`-75%`, `128.0 MB`).
- **Why it breaks (`breaks_at`):** Once `E_s > 2` (past `25%` shared), additional shared experts cannot capture zero-mean domain-specialized variance and instead starve the routed budget `k`. At `E_s = 6, k = 2`, routed specialization rank collapses to `12` (vs `36` required per domain), causing severe underfitting while wall-clock latency hits the compute floor (`2.749 ms`, identical to `E_s = 5..8`) with zero further speedup.
- **Verified quantitative failure:**
  - `MSE = 0.55172` (`3.14x` worse than `ShareRoute-CapOpt`'s `0.17585`).
  - `SQNR = 9.83 dB` (`-4.97 dB` quality loss vs `14.80 dB`).

---

## 3. `[NOT PROMISING]` Equal-FLOP Dense FFN (`E_s = 8, k = 0`, 100% Shared)
- **Idea:** Eliminate All-to-All communication and routing overhead completely by running an equal-FLOP Dense FFN (`Active Params = 150.99M`, `A2A = 0.0 MB`).
- **Why it breaks (`breaks_at`):** With `k = 0`, total stored capacity collapses from `1245.7M` parameters (`E_s + N_r = 66` experts) to `151.0M` (`8.25x` smaller model capacity; Theorem `total_sparse_capacity_dominates_dense`). A single global operator must average across all 8 orthogonal domains, causing catastrophic domain interference.
- **Verified quantitative failure:**
  - `MSE = 2.05941` (`11.71x` worse than `ShareRoute-CapOpt`'s `0.17585`).
  - `SQNR = 4.11 dB` (`-10.69 dB` quality loss vs `14.80 dB`).

---

## 4. `[NOT PROMISING]` Under-Shared Single-Slot MoE (`E_s = 1, k = 7`, 12.5% Shared)
- **Idea:** Add only a single minimal shared expert (`E_s = 1`, shared rank `6 < common_rank = 12`) to partially offload common knowledge.
- **Why it breaks (`breaks_at`):** Because `E_s = 1` covers only 50% of the common-knowledge subspace, half of the shared subspace still leaks into all `N_r` routed experts (`RedCos = 0.2763`, `2.53x` higher than `E_s = 2`), leaving `64.0 MB` of avoidable All-to-All traffic and `0.763 ms` of avoidable latency on the table while still yielding worse MSE (`0.17708` vs `0.17585`).
- **Verified quantitative failure:**
  - `RedCos = 0.2763` (`2.53x` higher redundancy than `E_s = 2`'s `0.1091`).
  - `Wall = 5.341 ms` (`+16.7%` slower) and `A2A = 448.0 MB` (`+16.7%` higher traffic) than `ShareRoute-CapOpt`.
