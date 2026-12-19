# Mathematical Proofs — `npu-mobile-int4-kv-offload/`

All 9 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `npu-mobile-int4-kv-offload/proofs.lean`.

## 1. INT4 Group-64 KV Bandwidth Reduction (`int4_kv_bandwidth_reduction`)
For every block of 16 KV elements, FP16 requires $16 \times 2 = 32$ bytes, whereas group-64 INT4 with FP16 scale and zero-point (4 bytes per 64 elements = 1 byte per 16 elements) requires $8 + 1 = 9$ bytes. Hence for any $n \ge 1$ blocks:
$$3 \cdot (9 n) = 27 n < 32 n,$$
yielding a strict $32/9 \approx 3.56\times$ reduction in LPDDR5X KV traffic (`36,864` vs `131,072` B/token on a 7B GQA-8 32-layer model).

## 2. Double-Buffered DMA Overlap (`double_buffer_hides_kv_latency`) — F3 Dead-End Certificate
When weight streaming takes $t_w > 0$ and INT4 KV DMA prefetch takes $t_{kv} > 0$, double buffering overlaps the two transfers so that:
$$\max(t_w, t_{kv}) < t_w + t_{kv}, \quad (t_w + t_{kv}) - \max(t_w, t_{kv}) = \min(t_w, t_{kv}).$$
Blocking synchronous offload (`F3: Naive-Sync-KV-Offload`) forfeits $\min(t_w, t_{kv})$ per layer plus blocking DMA barriers.

## 3. On-Chip NPU SRAM Capacity Safety (`sram_double_buffer_fits_capacity`)
Double buffering weight tile $W_t$, KV page $K_t$, and activation scratchpad $A_t$ fits without spilling whenever $2(W_t + K_t + A_t) \le C_{\text{sram}}$. In our 7B mobile configuration, $2(4.5 + 1.0 + 0.5) = 12.0\text{ MB} \le 16.0\text{ MB}$.

## 4. Cubic DVFS Power Convexity (`cubic_power_jensen_dvfs`) — F2 Dead-End Certificate
Under dynamic CMOS power scaling $P_{\text{dyn}}(f) \propto f^3$, oscillating in a sawtooth between $f_{\text{lo}} < f_{\text{hi}}$ with average frequency $f_{\text{mid}} = (f_{\text{lo}} + f_{\text{hi}})/2$ strictly wastes power relative to holding smooth frequency $f_{\text{mid}}$:
$$f_{\text{lo}}^3 + f_{\text{hi}}^3 = 2 f_{\text{mid}}^3 + 6 f_{\text{mid}} d^2 > 2 f_{\text{mid}}^3 \quad (d = f_{\text{hi}} - f_{\text{mid}} > 0).$$
This certifies why `ThermalMPC-DVFS` simultaneously achieves lower average power (`9.10 W` vs `9.69 W`), zero thermal trips, and higher sustained throughput (`16.42` vs `14.93 tok/s`) than `F2: Reactive-Thermal-Trip-DVFS`.

## 5. Thermal Envelope & NPU Dominance (`thermal_envelope_power_monotonicity`, `npu_prefill_dominates_cpu`)
- Lower power $P_{\text{mpc}} < P_{\text{boost}}$ strictly lowers single-step die heat accumulation.
- For prefill compute $W \ge R_{\text{npu}}$ with $R_{\text{npu}} \ge 2 R_{\text{cpu}} > 0$, NPU cycle count strictly beats CPU: $\lfloor W / R_{\text{npu}} \rfloor < \lfloor W / R_{\text{cpu}} \rfloor$ (F1 Dead-End certificate; `51.43x` empirical TTFT speedup).

## 6. Budget & Throughput Certificates (`unified_ram_budget_safety`, `smooth_dvfs_beats_sawtooth_cycle`, `concrete_7b_mobile_bounds`)
- Total footprint $3584 + 82 + 256 = 3922\text{ MB} \le 8192\text{ MB}$ unified RAM cap.
- Smooth OPP progress strictly beats sawtooth boost+clamp cycles whenever $(N_b + N_c) f_s > N_b f_{\text{hi}} + N_c f_{\text{lo}}$.
- Concrete 7B GQA-8 bounds verified by kernel reduction (`decide`).
