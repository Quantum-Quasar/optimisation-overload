# Ledger: Lookup-Argument (Halo2/Lasso) Quantized Fixed-Point Neural Inference Proving
- **Directory:** `zkml-snark-quantized-inference/`
- **Audit Section(s):** Wave 34 — Verifiable ZKML Inference & Lookup-Argument Proving
- **Verification Contract:** `python3 zkml-snark-quantized-inference/verify.py` (`PASS`)
- **Last Updated:** Wave 34 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `LassoChunkedLookupProver`** | `[PROMISING]` | **128.0x** table reduction (512 vs 65,536 rows), **9.20x** prover speedup vs F1, **4.40x** vs F2 at `b=16, c=2` | Exact over $\mathbb{F}_{2^{61}-1}$ (`0` violations) | $c$-limb subtable decomposition shrinks table commitment from $O(2^b)$ to $O(c \cdot 2^{b/c})$ |
| **Algo 2: `ParetoBitWidthAllocator`** | `[PROMISING]` | Exact 3-point Pareto frontier; selects `(b=16, c=2)` with **0.11%** rel L2 err (`domain=16,384`, `cost=327,680`) | Exact Pareto frontier | Jointly optimizes quantization bit-width $b$ and limb count $c$ under accuracy & FFT domain rounding |
| **F1: `NaiveBitDecompR1CS`** | `[NOT PROMISING]` | **131,072** FFT domain (`87,040` nonlin rows); **9.20x** higher prover cost (`3,014,656`) | Exact | $(2b+8)$ boolean+polynomial constraints per scalar blow up circuit size |
| **F2: `MonolithicHalo2Lookup16Bit`** | `[NOT PROMISING]` | **65,536** table rows (**128.0x** waste); **4.40x** higher prover cost (`1,441,792`) | Exact | Unchunked $2^b$ table commitment dominates FFT domain whenever $2^b > N_{\text{witness}}$ |
| **F3: `UnscaledInt4NoRescale`** | `[NOT PROMISING]` | **106.76%** relative L2 inference error (`1.0676` vs `0.0011`) | Fails accuracy | Aggressive $b=4$ fixed-point truncation destroys neural inference fidelity |

## Reusable Verified Primitives (For Other Problems)
- **`LassoLimbSubtableDecomposer`**: Exact base-$2^{b/c}$ limb decomposition & prime-field $\mathbb{F}_{2^{61}-1}$ rescaling/ReLU witness verifier (`quantized_mlp_forward_and_prove` in `zkml-snark-quantized-inference/simulator.py`, Lean 4 `lasso_two_limb_strict_table_reduction`, `lasso_16bit_exact_128x_table_reduction`, `limb_reconstruction_exact_div_mod`).
- **`BitWidthProverParetoSolver`**: Joint `(bit_width, limbs)` Pareto optimizer balancing fixed-point L2 error against Plonkish MSM+NTT prover cost (`compute_pareto_frontier`, Lean 4 `pareto_dominance_transitivity`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Proving fixed-point rescaling and nonlinear activations via explicit $b$-bit boolean decomposition and degree-7 polynomial approximations in R1CS.
  - **`breaks_at`:** $b \ge 8$ (at $b=16$, nonlinear rows explode to 87,040, forcing a 131,072 FFT domain and 9.20x higher prover cost than Lasso).
  - **`salvage`:** Linear MAC packing remains reusable; replace boolean range/activation gates with Lasso subtable lookups.
  - **`closeness`:** Only competitive for purely linear circuits with zero activations or rescalings.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Using a monolithic unchunked $2^b$-row Halo2 lookup table at $b \ge 16$.
  - **`breaks_at`:** $2^b > N_{\text{witness}}$ (at $b=16$, the 65,536-row table is 128x larger than Lasso's 512-row 2-limb subtable and forces 4.40x higher prover cost).
  - **`salvage`:** Single-table Halo2 lookup remains optimal for $b \le 8$ ($2^8 = 256$ rows).
  - **`closeness`:** Only viable when $b \le 10$ or when total circuit rows already exceed $2^b$.
- **`kind`:** `counterexample`
  - **`strategy`:** F3 — Aggressive 4-bit fixed-point quantization (`b=4`) to minimize SNARK circuit size.
  - **`breaks_at`:** $b \le 6$ on multi-layer MLPs with signed activations (at $b=4$, relative L2 inference error explodes to 106.76%).
  - **`salvage`:** 4-bit subtables are useful as *limbs* of a 16-bit 4-limb Lasso decomposition (`b=16, c=4`, 64 table rows, 0.11% error), not as standalone 4-bit weights/activations.
  - **`closeness`:** Only usable with quantization-aware training (QAT) and per-channel floating scales.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LassoChunkedLookupProver` to quantized Transformer Softmax (`exp` + reciprocal) via 3-limb 24-bit subtables (`21,845x` table reduction proved in Lean 4 Theorem 3).
- [ ] Integrate Folding Schemes (HyperNova/ProtoStar) to amortize multi-layer MLP proving across $L=32$ layers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 34 (ZKML SNARK Quantized Inference):** `[Empirical Note — Promising]` `LassoChunkedLookupProver` + `ParetoBitWidthAllocator` proves 16-bit fixed-point MLP inference over $\mathbb{F}_{2^{61}-1}$ with `0` constraint violations and `0.11%` rel L2 error, achieving `128.0x` lookup table reduction (512 vs 65,536 rows), `9.20x` prover speedup vs bit-decomposition R1CS, and `4.40x` vs monolithic Halo2 (`zkml-snark-quantized-inference/`, 10 Lean 4.36.0 theorems).
