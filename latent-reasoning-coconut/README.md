# Continuous Latent-Space Reasoning (Coconut) vs. Explicit CoT (`latent-reasoning-coconut/`)

Empirical, mathematical, and systems-roofline lab evaluating **Continuous Latent Reasoning (Coconut / looped-transformer recurrent depth)** against **Explicit Discrete Chain-of-Thought (CoT)** and **Hybrid Periodic Discrete-Readout Anchoring**.

## Quick Verification (< 5s, Deterministic)

```bash
python3 verify.py && python3 -m pytest -q
```

Run the full structured JSON report:

```bash
python3 experiments.py
```

## Directory Contents
- `benchmarks_data.py`: Deterministic generators for (1) ProsQA-style DAG reachability with deceptive branching distractors ($N=16, D=4, b=3$) and (2) bijective multi-step modular arithmetic carry-chains ($M=16, K \in \{1, 2, 4, 8, 16, 32\}$).
- `models.py`: Pure-NumPy FP64 `LatentGraphTransformer` with exact analytical BPTT (`max_rel_err = 2.79e-10`), `superposition_capacity_experiment` (JL/Welch SNR scaling), `LatentRolloutStabilityAnalyzer` (Lyapunov exponent, norm ratio, Roy-Vetterli effective rank), and `ModularCarryReasoner` (discrete quantization error-correction vs. latent drift).
- `roofline.py`: H100-SXM5 (BF16 & FP8) analytical roofline quantifying LM-head GEMM elimination across Llama-3 1B/3B/8B/70B ($V=128{,}256$), KV-cache savings (Coconut vs. Looped-Scratchpad), and the **CoT + EAGLE-3 speculative-decoding incompatibility crossover $R^*(B, K)$**.
- `PROOFS.md`: Derivations of the superposition capacity bound ($k = O(d / \ln N)$), discrete argmax contraction vs. Lyapunov drift, RMSNorm projective rank collapse, and the EAGLE-3 crossover inequality.
- `verify.py` & `tests/test_latent_reasoning.py`: Deterministic verification contract and unit tests.
- `claim.json`: Machine-readable verification contract for independent Verifier agents.

## Key Verified Findings
1. **Branching Planning (ProsQA DAG, $D=4, b=3$):** Multi-stage curriculum Coconut achieves **`100.0%`** test accuracy in `4.0` latent steps and `1.0` LM-head call, beating Greedy Explicit CoT (**`60.0%`**, trapped by distractors) and matching DFS-Backtracking CoT (`100.0%`) with **`2.05×`** fewer forward steps and **`8.20×`** fewer LM-head projections.
2. **Curriculum Necessity (`[NOT PROMISING]` dead end):** Direct end-to-end latent training from scratch without Stage-0 CoT curriculum collapses to **`53.5%`** (near random chance) under the exact same architecture, seed, and 180-epoch budget.
3. **Horizon Stability ($K \in \{1..32\}$):** Unnormalized latent rollouts explode in norm (**`18.92×`** at $K=32$, $\hat{\lambda}=+0.0862$) and collapse to rank **`1.11`**. **RMSNorm alone** clamps norm to `1.000` yet still collapses effective rank to **`1.60`** (`abs_cos = 0.9927`). Adding **RMSNorm + Residual Anchoring** preserves norm `1.000` and effective rank **`49.56`** (`95.7%` of initial rank).
4. **Exact Symbolic Carry-Chains ($M=16$, $K \le 32$):** Pure continuous latent reasoning collapses from `100.0%` ($K=2$) to **`19.5%`** ($K=16$) and **`8.5%`** ($K=32$). Explicit CoT ($p=1$) and **Hybrid Periodic Discrete-Readout Anchoring ($p=2$)** both sustain **`100.0%`** across all $K \le 32$, with $p=2$ cutting LM-head calls by **`50.0%`**.
5. **H100-SXM5 Roofline & EAGLE-3 Crossover:** Skipping the BF16 LM-head ($V=128{,}256$) yields **`1.73×`** per-step speedup on Llama-3-1B FP8 (`1.18×` on 8B FP8, `1.04×` on 70B FP8). On $R=8\times$ planning tasks, Coconut achieves **`7.67×`** end-to-end speedup (8B BF16) and **`7.11×`–`32.0×`** KV-cache savings. However, because latent steps cannot use lossless token-level speculative decoding, Coconut **regresses** to **`0.72×`** (8B BF16) and **`0.55×`** (70B FP8) against CoT + EAGLE-3 whenever step compression $R < R^*$ (`4.17×` for 8B, `5.41×` for 70B FP8).
