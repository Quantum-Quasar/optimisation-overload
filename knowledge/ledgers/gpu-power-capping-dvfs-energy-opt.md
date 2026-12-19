# Ledger: Phase-Aware (Prefill vs Decode) GPU DVFS & Power-Cap Controller
- **Directory:** `gpu-power-capping-dvfs-energy-opt/`
- **Audit Section(s):** Wave 55 — Phase-Aware (Prefill vs Decode) GPU DVFS Frequency & Power-Cap Controller
- **Verification Contract:** `python3 gpu-power-capping-dvfs-energy-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 55 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Roofline-Phase-DVFS`** | `[PROMISING]` | **`-34.08%`** energy/token (`458.0 W` avg), **`+0.77%`** latency, **`+0.01%`** TTFT, **`0/400`** SLO violations | Exact FP64 roofline + Lean 4 (`roofline_mem_bound_invariance`) | Drops SM clock to HBM roofline knee during decode while keeping prefill at `1980 MHz` |
| **Algo 2: `SLO-Slack-PowerCap-DVFS`** | `[PROMISING]` | **`-36.66%`** energy/token (`431.6 W` avg), **`+2.72%`** (<3%) latency, **`0/400`** SLO violations | Exact FP64 roofline + Lean 4 (`three_percent_latency_envelope`) | Adds SLO-slack prefill clock trimming (`1782 MHz`) where $dP/df$ is steepest |
| **F1: `MaxFreq-NoDVFS-700W`** | `[NOT PROMISING]` | **`0.00%`** energy savings (`700.0 W` constant, `1.81187 J/tok`) | Exact FP64 | Burns full SM dynamic power while stalled on HBM3e during decode |
| **F2: `Static-PowerCap-320W`** | `[NOT PROMISING]` | **`+64.94%`** TTFT blowup, **`+11.11%`** latency, **`400/400`** TTFT SLO violations | Exact FP64 + Lean 4 (`static_cap_prefill_slo_violation`) | Phase-blind low clock (`1200 MHz`) starves compute-bound prefill |
| **F3: `Naive-PerToken-MicroDVFS`** | `[NOT PROMISING]` | **`167,490`** DVFS switches (`209x` Algo 2), **`+11.11%`** latency penalty | Exact FP64 + Lean 4 (`phase_switch_amortization`) | Per-token PLL relock stalls destroy latency budget |

## Reusable Verified Primitives (For Other Problems)
- **`AnalyticalDecodeRooflineKnee`**: Computes $f_{\text{knee}}(B) = \text{clip}(f_{\max} \cdot AI_{\text{decode}} / AI_{\text{ridge}}, f_{\min}, f_{\max})$ directly from batch size and KV length (`gpu-power-capping-dvfs-energy-opt/simulator.py:_roofline_decode_knee_mhz`, proved in `proofs.lean:roofline_mem_bound_invariance`).
- **`SLOSlackPrefillTrimmer`**: Trims prefill SM clock inside TTFT SLO headroom to capture steepest super-linear $dP/df$ savings without violating SLOs (`simulator.py:run_dvfs_controller`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Uncapped static max-frequency (`1980 MHz`, `700 W` TDP) serving across both prefill and decode.
  - **`breaks_at`:** Any HBM-bound decode batch ($B \le 32$, $AI \ll 500$ FLOP/byte): wastes `34–37%` datacenter energy per token for `<1%` latency difference.
  - **`salvage`:** `1980 MHz` remains optimal strictly during compute-bound prefill (used by Algo 1).
  - **`closeness`:** Only justified at huge batch sizes ($B \ge 256$) where decode itself becomes compute-bound.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Phase-blind static low-frequency power cap (`1200 MHz`) applied uniformly to prefill and decode.
  - **`breaks_at`:** Compute-bound prefill prompts (`512–3072` tokens): TTFT jumps `+64.94%`, latency jumps `+11.11%`, and `400/400` requests violate TTFT SLO.
  - **`salvage`:** Low SM frequency (`~1000–1200 MHz`) is ideal once isolated strictly to the decode phase.
  - **`closeness`:** Only viable on disaggregated decode-only worker pools (never on co-located prefill+decode GPUs).
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Unfiltered reactive per-token DVFS polling without phase-boundary hysteresis.
  - **`breaks_at`:** Hardware PLL relock + pipeline drain overhead (`~2.5 ms` per transition) across `167,490` switches: blows up latency by `+11.11%` (nearly `4x` the `3%` budget).
  - **`salvage`:** Phase-boundary switching (`2` switches/request in Algo 1/2) amortizes transition cost to `<0.02%`.
  - **`closeness`:** Only viable if future on-die integrated voltage regulators (FIVR) cut transition latency below `10 us`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SLO-Slack-PowerCap-DVFS` with disaggregated P/D serving (`disaggregated-pd-routing/`) to apply permanent knee capping on decode pools and slack-aware DVFS on prefill pools.
- [ ] Couple with campus-level BESS demand-response (`battery-bess-peak-shaving-ai/`) for dynamic grid-carbon-aware TDP capping.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 55 (Phase-Aware GPU DVFS Energy Optimization):** `[Empirical Note — Promising]` `Roofline-Phase-DVFS` and `SLO-Slack-PowerCap-DVFS` cut datacenter GPU energy/token by **`34.08%`** and **`36.66%`** at only **`+0.77%`** and **`+2.72%`** latency overhead (`0/400` TTFT SLO violations), falsifying static global power caps (`+64.94%` TTFT, `100%` SLO failure) and reactive per-token DVFS thrashing (`+11.11%` latency) (`gpu-power-capping-dvfs-energy-opt/`, 9 Lean 4.36.0 theorems).
