# Joint Speculative Decoding + Dynamic KV-Cache Compression Co-Optimization (`speculative-kv-compress-coopt/`)

**Wave 17 (Extension Loop 3/5 — 2027+ Silicon & Fabrics)**

## Problem Statement

Prior labs (`kv-eviction-quant-lab/`, `speculative-tree-medusa-eagle/`, `e2e-inference-stack-sim/`) optimized KV-cache compression and speculative decoding in isolation. Composing them naively triggers four coupled failure modes across 8K–128K context and batch sizes $B \in [1, 64]$:

1. **Exactness Breakage (`Lossy-Target-Verify`):** If the target verifies against lossy evicted KV (H2O / StreamingLLM), target distribution parity ($\text{TVD} = 0$) is permanently broken ($\text{TVD} \in [0.9575, 0.9728]$ on NIAH, needle recall $100\% \to 9.4\%$).
2. **Acceptance-Rate Collapse (`OverAggressive-DraftKV-10%`):** If the draft model uses aggressively compressed 10%-budget 2-bit KV at long context ($L \ge 32\text{K}$), $D_{\text{KL}}(q_0 \| q_r)$ spikes on long-range/needle tokens, collapsing $\alpha$ to $0.060\text{–}0.096$ and regressing throughput below plain Autoregressive decoding ($0.719\times\text{–}0.928\times$ AR).
3. **HBM Capacity Blowup (`Duplicated-DraftTarget-KV`):** Maintaining separate draft and target KV caches inflates HBM footprint to $635.2\text{ GB}$ (even with 70% prefix sharing) or $1,870.0\text{ GB}$ (unshared) at $B=64, L=128\text{K}$ — OOMing a $576\text{ GB}$ Rubin-2027 (TP=2) node.
4. **High-Batch $\gamma$ Cliff (`Fixed-Gamma8-SpecDecode`):** Static $\gamma = 8$ at $B=64, L=128\text{K}$ crosses the attention/FFN compute cliff while paying $8\times$ draft KV reads, regressing throughput $-40.3\%$ to $-42.5\%$ vs adaptive $\gamma^*(L, B)$.

## Novel Algorithms

1. **`ExactSync-SpecKV`** (`algorithms.py:ExactSyncSpecKVController`): Asymmetric draft-compressed / target-exact rejection sampling (guaranteeing exact target distribution parity $\text{TVD} < 10^{-15}$) coupled with an online KL-guided controller solving for optimal $(r^*(L, B), b^*(L, B), \gamma^*(L, B))$ subject to the Pinsker-TVD certified acceptance-rate floor $\alpha(r) \ge \alpha_0 - \sqrt{\frac{1}{2} D_{\text{KL}}(q_0 \| q_r)}$.
2. **`BitPlane-DualView KV`** (`algorithms.py:compute_hbm_footprint_gb`, `step_latencies_ms`): Shared-page zero-copy prefix cache + bitplane-split physical layout (draft fetches only Quest top-$r$ pages of the 4-bit MSB coarse plane; target reads coalesced MSB+LSB planes once per $\gamma+1$ tokens for bit-exact FP8 verification with $3.125\%$ Quest metadata overhead and zero duplicate draft KV).

## Headline Quantitative Results

Evaluated on `Rubin-2027-HBM4 (TP=2, 576 GB, 26 TB/s, 20 PFLOPS FP8)` and `B200-SXM (TP=2, 384 GB, 16 TB/s)` serving Llama-3-70B FP8 target + 8B draft across $L \in \{8\text{K}, 32\text{K}, 64\text{K}, 128\text{K}\}$, $B \in \{1, 8, 32, 64\}$ (70% shared prefix):

| Metric / Regime | `ExactSync-SpecKV + BitPlane-DualView` | Baseline / Dead End | Delta / Outcome |
| :--- | :---: | :---: | :--- |
| **Exactness Parity (all $L, r, b$)** | Max $\text{TVD} = 2.446 \times 10^{-16}$ | `Lossy-Target-Verify` NIAH $\text{TVD} = 0.9575\text{–}0.9728$ | Exact ($\text{TVD} < 10^{-15}$), 100% vs 9.4% NIAH recall |
| **Multi-Step Joint TVD ($H=3, V=4$)** | $8.388 \times 10^{-17}$ | Exact target chain | Bit-level FP64 exactness |
| **50K Monte Carlo $\chi^2$ ($L=128\text{K}$ NIAH)** | $\chi^2 = 14.6576$ ($p = 0.1987$) | Exact target distribution | `PASS` (empirical $\text{TVD} = 0.00119$) |
| **TVD & Pinsker Bound Violations** | `0 / 64` | Theoretical lower bounds | 100% certified across all $(L, r, b)$ |
| **Standard Throughput ($B=64, L=128\text{K}$)** | `1.977x` AR ($\gamma^*=4, r^*=0.35, b^*=4$) | `SpecDecode-Uncompressed` `1.324x` AR | **`+49.33%`** vs uncompressed SpecDecode |
| **HBM KV Bandwidth Reduction ($B=64, L=128\text{K}$)** | `-49.63%` per token (`-54.16%` at $L=8\text{K}$) | Plain Autoregressive exact KV | Nearly $2\times$ KV bandwidth saved |
| **HBM Footprint ($B=64, L=128\text{K}$)** | `488.4 GB` (`FITS` 576 GB Rubin TP=2) | `Duplicated-KV` `635.2 GB` (shared) / `1,870.0 GB` (unshared) | **`-146.8 GB` to `-1,381.6 GB`** (avoids OOM) |
| **NIAH Throughput ($B=64, L=128\text{K}$)** | `1.903x` AR (auto-widens $r^* = 0.50$) | `DE2 (10%-2b)` `0.928x` AR (`0.719x` at $B=1, 32\text{K}$) | Avoids $<1.0\times$ AR latency regression |
| **High-Batch $\gamma$ Cliff ($B=64, L=128\text{K}$)** | `1.977x` (Std) / `1.903x` (NIAH) | `DE4 (Fixed gamma=8)` `1.137x` | **`+73.9%` / `+67.4%`** over static $\gamma=8$ |

## Machine-Checked Lean 4 Proofs

`speculative-kv-compress-coopt/proofs.lean` proves **10 core theorems** (plus 5 helper lemmas) in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms):
- Exactness of asymmetric draft-compressed rejection sampling (`asymmetric_rejection_sampling_exact_pointwise`, `asymmetric_rejection_sampling_exact_distribution`)
- Lossy-target verification exactness violation (`lossy_target_verify_breaks_exactness`)
- TVD triangle & Pinsker contraction acceptance-rate lower bounds (`acceptance_rate_tvd_triangle_lower_bound`, `pinsker_tvd_contraction_lower_bound`)
- Draft-compression & speculative-vs-AR break-even inequalities (`draft_compression_breakeven_inequality`, `speculative_vs_autoregressive_breakeven`)
- `BitPlane-DualView` zero-copy HBM capacity savings & draft bandwidth reduction (`zerocopy_dualview_hbm_capacity_savings`, `bitplane_draft_bandwidth_reduction`)
- High-batch fixed-$\gamma$ compute/bandwidth cliff (`fixed_gamma_high_batch_cliff`)

## Reproduction Commands

```bash
/usr/bin/lean speculative-kv-compress-coopt/proofs.lean
python3 speculative-kv-compress-coopt/verify.py
python3 -m pytest -q speculative-kv-compress-coopt/
python3 speculative-kv-compress-coopt/benchmark.py
```
