# `sub100us-cpo-moe-pd`: Sub-100µs CPO & Fast-OCS for MoE All-to-All & Disaggregated PD KV Transfers

**Wave 25 (2028+ Frontier #1):** Pushes beyond slow $T_{\text{epoch}} \ge 100\text{ ms}$ MEMS-OCS (`photonic-optical-interconnect-sim/`) into sub-100µs (`0.2–50 µs`) silicon-photonic fast-OCS + Co-Packaged Optics (`4.0 pJ/bit`, `1.6–3.2 Tbps/port`), completely eliminating electrical spine switches across 1K–64K GPUs while strictly controlling slot synchronization, guard-band overhead, and Zipfian MoE traffic skew.

## Novel Algorithms

1. **`SlotSync-CPO-MoE`** (`simulator.py`): Demand-aware Birkhoff-von Neumann (BvN) / quantized-slot fast-OCS circuit scheduler with guard-band amortization. Decomposes pod-to-pod Zipfian MoE demand matrices into strictly contention-free injective permutation matchings (`0.0%` optical drops) and aggregates microbatch/layer-tile slots to $t_{\text{slot}} \ge 10\,\mu\text{s}$ ($t_g = 1.0\,\mu\text{s}$), maintaining `90.9%–98.0%` optical goodput while allocating slot duration proportional to Zipfian expert demand.
2. **`OptiPipe-PD`** (`simulator.py`): Direct sub-100µs optical circuit setup (`t_g = 1.0 us`) paired with layer-wise streaming of disaggregated Prefill-to-Decode (PD) KV caches over `1.6–3.2 Tbps` CPO links. Whenever $t_{\text{kv}} \le t_{\text{comp}}$, all $L - 1$ intermediate layer KV transfers are 100% hidden behind prefill compute.

## Headline Quantitative Results

### 1. Scale Sweep (1K–64K GPUs, Zipf $\alpha = 1.2$, 1.6T CPO vs Baselines)

| Scale (GPUs) | CPO vs Elec Energy (pJ/bit) | Elec Switches vs CPO Spine | `SlotSync-CPO-MoE` (µs) | 800G IB Clos (µs) | 10ms MEMS-OCS (µs) | Unsync OBS Drop (%) | Uniform TDMA (µs) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1,024 (2-tier) | **4.0** vs 31.5 (**7.88×**) | 48 vs **0** | **175.0** | 387.6 (2.21×) | 10,160.0 (58.1×) | 46.9% | 903.3 (5.2×) |
| 4,096 (3-tier) | **4.0** vs 56.5 (**14.13×**) | 320 vs **0** | **176.0** | 438.0 (2.49×) | 10,160.0 (57.7×) | 58.2% | 3,017.5 (17.1×) |
| 16,384 (3-tier) | **4.0** vs 56.5 (**14.13×**) | 1,280 vs **0** | **176.0** | 438.0 (2.49×) | 10,160.0 (57.7×) | 67.2% | 10,606.3 (60.3×) |
| 32,768 (3-tier) | **4.0** vs 56.5 (**14.13×**) | 2,560 vs **0** | **176.0** | 438.0 (2.49×) | 10,160.0 (57.7×) | 70.8% | 20,186.5 (114.7×) |
| 65,536 (3-tier) | **4.0** vs 56.5 (**14.13×**) | 5,120 vs **0** | **176.0** | 438.0 (2.49×) | 10,160.0 (57.7×) | 74.0% | 38,724.6 (220.0×) |

At 64K GPUs full-bisection (1.6 Tbps/GPU), CPO + Fast-OCS cuts fabric power from **5.92 MW** to **0.42 MW**.

### 2. `OptiPipe-PD` Layer-Wise KV Pipeline ($L = 64$ Layers, 70B GQA-8 TP=8)

| Context | `OptiPipe-PD` 1.6T (µs) | `OptiPipe-PD` 3.2T (µs) | Bulk CPO (µs) | 800G IB Clos (µs) | 10ms MEMS-OCS (µs) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 8K | **21.0** | **11.0** | 1,281.0 (61.0×) | 3,206.0 (152.7×) | 11,280.0 (537.1×) |
| 32K | **81.0** | **41.0** | 5,121.0 (63.2×) | 12,806.0 (158.1×) | 15,120.0 (186.7×) |
| 64K | **161.0** | **81.0** | 10,241.0 (63.6×) | 25,606.0 (159.0×) | 20,240.0 (125.7×) |
| 128K | **321.0** | **161.0** | 20,481.0 (63.8×) | 51,206.0 (159.5×) | 30,480.0 (95.0×) |

### 3. Falsified Dead Ends (F1–F4)

- **F1 (Per-Token `<1 µs` Switching):** At $t_{\text{slot}} \in \{0.2, 0.5, 0.8\}\,\mu\text{s}$ ($t_g = 1.0\,\mu\text{s}$), guard-band overhead hits `83.3%–55.6%` (`>50%`), collapsing goodput to `16.7%–44.4%`.
- **F2 (Unsynchronized Fast-OCS / OBS):** Bufferless optical collisions under Zipfian MoE traffic ($\alpha = 1.2, \rho = 0.70$) cause `58.01%` Monte Carlo drops (`58.24%` analytical; `46.9%–74.0%` across 1K–64K GPUs), collapsing goodput to `7.85%` (`12.14×` worse than `SlotSync-CPO-MoE`).
- **F3 (Skew-Blind Uniform TDMA):** Wastes `88.8%–96.3%` of optical slots (`>80%`) for $\alpha \in [0.8, 1.5]$, inflating makespan `17.14×` at $P=64, \alpha=1.2$ (`220.0×` at 64K GPUs).
- **F4 (3-Tier Electrical Spine Scaling):** Incurs `56.5 pJ/bit` (`>30 pJ/bit`, `14.13×` worse than CPO `4.0 pJ/bit`) and `5,120` electrical switches at 64K GPUs.

## Exact Reproduction Commands

```bash
/usr/bin/lean sub100us-cpo-moe-pd/proofs.lean
python3 sub100us-cpo-moe-pd/verify.py
pytest -q sub100us-cpo-moe-pd/
```
