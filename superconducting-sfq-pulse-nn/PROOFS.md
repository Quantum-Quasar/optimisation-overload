# Mathematical Proofs & Formal Guarantees: `superconducting-sfq-pulse-nn`

All 10 structural theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. 4.2K Cryocooling Wall-Plug Amplification & RSFQ vs AQFP
At liquid-Helium temperature $T = 4.2\,\text{K}$ ($T_{\text{amb}} = 300\,\text{K}$), $\text{COP}_{\text{Carnot}} = 4.2/295.8 = 0.01420$. With practical GM/pulse-tube efficiency $\eta_{4\text{K}} = 0.157$, the wall-plug refrigeration multiplier is $M_{4\text{K}} = 449.59\times$ (`cryo_4k_wall_amplification`).
- **Static-biased RSFQ (F1):** DC bias resistors add $22\times$ static dissipation (`rsfq_static_bias_multiplier`), yielding $16,991.70\,\text{fJ/MAC}$ wall-plug (`308.94x` worse than 300K 3nm CMOS at $55\,\text{fJ/MAC}$).
- **Adiabatic AQFP (Algo 1):** Eliminating static bias resistors and operating adiabatically at $12\,\text{zJ/JJ}$ ($4.0\,\text{GHz}$, $L=8$ pulse cycles) achieves $21.82\,\text{fJ/MAC}$ wall-plug (**2.52x better than 300K CMOS** even after the $449.59\times$ cooling penalty, `aqfp_beats_rsfq_on_die`, `sfq_wall_plug_beats_cmos`).

## 2. Josephson-Junction Jitter Timing Envelope
Across $D$ unretimed JJ logic stages, independent per-stage thermal/quantum jitter $\sigma_{\text{JJ}} = 0.35\,\text{ps}$ accumulates as $\sigma_{\text{tot}}(D) = \sigma_{\text{JJ}}\sqrt{D}$ (`jitter_variance_monotone_in_depth`, `retiming_reduces_jitter_variance`). With clock skew $t_{\text{skew}} = 1.8\,\text{ps}$, timing-slip BER is $\frac{1}{2}\text{erfc}((\frac{1}{2 f_{\text{clk}}} - t_{\text{skew}})/(\sqrt{2}\,\sigma_{\text{tot}}(D)))$. Pushing $f_{\text{clk}} = 50\,\text{GHz}$ across $D=64$ unretimed stages drives BER to `0.0017` (6 orders of magnitude above the $10^{-9}$ cap).

## 3. 4.2K I/O Weight-Reuse Amortization Bound ($R^*$)
Streaming INT8 weights from 300K DRAM into 4.2K incurs $64\,\text{fJ/weight}$ on the 4.2K stage ($28,774\,\text{fJ/weight}$ wall-plug!). Beating 300K CMOS requires amortizing each fetched weight over at least $R^*$ MACs (`io_reuse_amortization_bound`, `offchip_io_swamps_superconducting_compute`):
$$R^* = \left\lceil \frac{E_{\text{IO},4\text{K}}}{E_{\text{CMOS}}/M_{4\text{K}} - E_{\text{comp},4\text{K}}} \right\rceil = 610.$$

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)
1. `rsfq_static_bias_multiplier`
2. `aqfp_beats_rsfq_on_die`
3. `cryo_4k_wall_amplification`
4. `jitter_variance_monotone_in_depth`
5. `timing_margin_shrinks_with_skew`
6. `retiming_reduces_jitter_variance`
7. `io_reuse_amortization_bound`
8. `offchip_io_swamps_superconducting_compute`
9. `sfq_wall_plug_beats_cmos`
10. `shorter_stream_boosts_throughput`
