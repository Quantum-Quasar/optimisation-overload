# `memory-centric-pim-hbm4-sim`: HBM4 Base-Die Logic / PIM Decode Offloads vs. GPU Tensor Core Crossover

Investigates 2027+ **HBM4 custom logic base dies** (`2048-bit` external interface/stack, `4×–8×` bank-internal bandwidth, strict `15–25 W/stack` thermal ceiling, low TOPS) against **B200 (HBM3e)** and **Rubin-class (HBM4)** GPU Tensor Cores across batch size $B$ and context length $L$ for **Llama-3-70B Dense** and **DeepSeek-671B-MoE** decode.

## Novel Algorithms

1. **`RooflineDispatch-HBM4-PIM` (`algorithms.py`)**: Per-operator hybrid GPU + HBM4-PIM scheduler with closed-form thermal-budget gating ($P_{\text{stack}} \le P_{\text{TDP}} \implies T_j \le 85^\circ\text{C}$ invariant) and latency-saved-per-Watt prioritization. Routes compute-bound dense projections/prefill to GPU Tensor Cores while keeping memory-bound bank-local KV attention and low-$B_{\text{eff}}$ MoE routed experts on HBM4-PIM.
2. **`BankTileStream-PIM` (`algorithms.py`)**:
   - **Online Tile-Max Streaming Attention**: Bank-local FlashDecoding log-sum-exp partial reductions $(m_s, \ell_s, \tilde{o}_s)$ across HBM4 stacks, cutting pin traffic from $O(L)$ to $O(N_s (d_h + 2))$ (`15.8×` at $L=16\text{K}$, `126.0×` at $L=128\text{K}$) with `0.000e+00` (`<1e-12`) FP64 parity even under $\pm 12\sigma$ outlier logits.
   - **Near-Bank INT4-to-FP16 Dequantization Fusion**: Output-stationary group-128 INT4 dequantization fused with bank-local MACs (`8.882e-15` FP64 parity, zero partial-sum pin traffic).

## Exact Crossovers (Rubin-HBM4-PIM 6×-int, 20 W/stack vs. Rubin GPU 16 TB/s)

- **Closed-form arithmetic intensity & dense batch crossovers:**
  - $I^*_{\text{FP16}} = 16.00\text{ FLOP/B} \implies B^*_{\text{dense,FP16}} = 16$
  - $I^*_{\text{INT4}} = 18.40\text{ FLOP/B} \implies B^*_{\text{dense,INT4}} = 4.89$
  - Thermal-feasible aggregate bank BW: `66.34 TB/s` at $AI=1$ (capped below `96.0 TB/s` raw by `20 W/stack`), `32.00 TB/s` at $AI=8$ (GQA-8 KV attention, `2.00×` Rubin pins).
- **Empirical Pure-PIM vs. Rubin GPU crossovers:**
  - **70B Dense FP16:** $B^*(1\text{K})=18$, $B^*(8\text{K})=21$, $B^*(32\text{K})=46$; $L^*(24)=15,024$, $L^*(32)=24,338$, $L^*(48)=33,653$.
  - **70B Dense INT4:** $B^*(1\text{K})=7$, $B^*(8\text{K})=8$, $B^*(32\text{K})=23$.
  - **671B-MoE FP16:** $B^*(1\text{K})=299$, $B^*(8\text{K})=488$ (**16.6×** extension over 70B Dense because 256 routed experts keep $B_{\text{eff}} = Bk / E_{\text{active}}(B)$ memory-bound).
  - **671B-MoE INT4:** $B^*(1\text{K})=89$, $B^*(8\text{K})=171$.

## Headline Quantitative Results

| Workload | B200 GPU | Rubin GPU | Pure-PIM (Gated) | `RooflineDispatch-HBM4-PIM` | Speedup (vs Rubin / B200) | Energy/tok Reduction (vs Rubin) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 70B Dense FP16 (`B=1, L=8K`) | 18.41 ms | 9.68 ms | 2.51 ms | **2.51 ms** | **3.86× / 7.34×** | **9.93×** (`5481.9 -> 552.1 mJ/tok`) |
| 70B Dense FP16 (`B=32, L=1K`) | 19.44 ms | 10.20 ms | 17.84 ms (`0.57×`) | **9.68 ms** | **1.05× / 2.01×** | 1.06× |
| 70B Dense FP16 (`B=64, L=128K`) | 361.71 ms | 181.34 ms | 120.54 ms | **95.28 ms** | **1.90× / 3.80×** | **4.39×** (`1788.1 -> 406.9 mJ/tok`) |
| 70B Dense INT4 (`B=32, L=32K`) | 48.48 ms | 24.72 ms | 26.01 ms (`0.95×`) | **13.80 ms** | **1.79× / 3.51×** | **3.37×** |
| 671B-MoE FP16 (`B=32, L=1K`) | 117.46 ms | 59.22 ms | 19.78 ms | **17.73 ms** | **3.34× / 6.62×** | **6.86×** (`1124.2 -> 164.0 mJ/tok`) |
| 671B-MoE FP16 (`B=64, L=128K`) | 679.16 ms | 340.07 ms | 161.75 ms | **155.00 ms** | **2.19× / 4.38×** | **5.81×** (`3314.5 -> 570.5 mJ/tok`) |
| 70B Dense FP16 Prefill (`L=2048`) | — | 80.37 ms | 1117.76 ms (`13.91×` slower) | **80.37 ms** | **1.00×** (0 ops to PIM) | 1.00× |

## Falsified Dead Ends

1. **Offloading Prefill / Large-Batch ($B \ge 32$) Dense GEMMs to PIM:** `13.91×` slower on `L=2048` prefill and `1.75×–6.51×` slower on short-context `B=32/64` dense decode.
2. **Ungated Thermal PIM:** Drives stack $T_j$ to `97.2°C–110.3°C` (`>95°C` PROCHOT), collapsing throughput `1.90×–2.11×` vs thermally-gated `RooflineDispatch-HBM4-PIM`.
3. **Unaligned Cross-Stack Pin Reduction:** 512-PC partial-sum flooding + DRAM row-buffer misses collapse throughput `2.36×–5.18×`.
4. **Naive 2-Pass FP16 Softmax Offload:** Overflows to `NaN`/`Inf` under $\pm 12\sigma$ outlier logits (`max(score) > 11.09`) and inflates long-context latency `1.26×–1.45×`.

## Reproduction & Verification

```bash
/usr/bin/lean memory-centric-pim-hbm4-sim/proofs.lean
python3 memory-centric-pim-hbm4-sim/verify.py
pytest -q memory-centric-pim-hbm4-sim/tests/
```
