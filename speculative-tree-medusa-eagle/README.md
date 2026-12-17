# Speculative Tree Decoding: Sequoia DP, Medusa, and EAGLE-2/3 Under Batched HBM Roofline

Algorithmic and systems research lab investigating optimal speculative draft tree topologies, exact lossless multi-branch verification, context-aware dynamic trees, and H100/B200 batched verification compute-wall crossovers.

## Quick Verification

```bash
python3 verify.py && python3 -m pytest -q
```

Full reproducible benchmark JSON dump:

```bash
python3 benchmarks.py
```

## Architecture & Modules

- **`tree_spec.py`**: `DraftTree` representation, exact causal tree-attention mask builder (`build_tree_attention_mask`), FP64 scaled-dot-product attention parity verifier (`verify_tree_attention_parity`), and exact lossless multi-branch rejection sampling for both stochastic sequential residual draws (`verify_node_stochastic_exact`) and deterministic distinct top-$k$ candidates (`verify_node_deterministic_exact`), with analytical single-step and multi-step joint $\text{TVD} = 0$ certifiers.
- **`tree_topologies.py`**: Linear chain baseline, static balanced & Medusa tapered trees, exact **Sequoia DP tree optimizer** (`sequoia_dp_optimize`, supporting stationary and depth-dependent acceptance profiles) with exhaustive brute-force oracle (`brute_force_optimal_tree_value`), **EAGLE-2/3 confidence-guided dynamic draft trees** (`build_eagle_dynamic_tree`) across Easy/Hard/Bimodal/Uncalibrated regimes, and a coupled Markov simulator quantifying **Medusa independent-head correlation loss** vs. autoregressive EAGLE drafting.
- **`roofline_model.py`**: Analytical H100-SXM5 (TP=4) and B200-SXM (TP=2) Llama-3-70B batched verification roofline model (`verify_latency_breakdown`), closed-form batch-size crossover solver $B^*(N)$ (`exact_batch_crossover`), draft-phase latency models (`medusa`, `eagle3`, `draft_8b`), and Sequoia hardware-aware joint optimizer $N^*(B)$ (`sweep_batched_roofline`).
- **`benchmarks.py`**: Deterministic end-to-end benchmark runner (~1.3s).
- **`verify.py`** & **`tests/test_speculative_tree.py`**: Fast (<5s) deterministic verification contract and 17-test `pytest` suite.

## Key Verified Results

1. **Exactness Parity ($\text{TVD} = 0$)**:
   - Flattened tree-masked attention matches sequential per-path autoregressive attention to **`5.55e-16`** max error across linear, balanced, Medusa, and Sequoia trees.
   - Analytical single-step rejection sampling $\text{TVD} \le 2.28 \times 10^{-16}$; multi-step ($H=3, V=4$) joint $\text{TVD} = 7.22 \times 10^{-17}$; 50,000-sample Monte Carlo $\chi^2 = 2.4633$ ($p = 0.9298$, PASS).
2. **Sequoia Exact DP vs. Static Baselines**:
   - Certified against brute-force enumeration of all ordered rooted trees ($N \in \{4,6,8\}$, max error `8.88e-16`).
   - At low $\alpha_1=0.40$ ($N=64$), Sequoia DP reaches **`2.8764`** tokens (`+72.6%` over linear chain `1.6667`, `+20.5%` over balanced binary `2.3875`).
   - At high $\alpha_1=0.85$ ($N=64$), Sequoia DP reaches **`9.3534`** tokens (`+92.9%` over flat Medusa `4.8500`, `+40.3%` over linear chain `6.6665`).
3. **EAGLE-2/3 Dynamic Trees vs. Static Trees ($N=16$)**:
   - On bimodal context-switching workloads (50% easy code / 50% hard reasoning), EAGLE-2/3 dynamic reaches **`6.9337`** tokens, beating Sequoia static DP (`5.9277`, **`+17.0%`**), linear chain (`6.6017`), balanced binary (`3.7029`), and Medusa static (`2.7620`).
   - **Dead End (Uncalibrated Draft Entropy)**: At $T_{\text{miscal}} = 2.8$ on easy tokens, dynamic reranking over-branches (`root branching 1.00 -> 3.99`, `depth 15.0 -> 5.19`), plunging **`-55.3%`** (`13.2444 -> 5.9141`).
4. **Medusa Correlation Loss vs. EAGLE Autoregressive Draft ($N=29$)**:
   - Under token-to-token coupling $c \in [0.50, 0.95]$, Medusa's unconditioned independent heads lose **`8.63%–16.28%`** total tokens (`-33.8%` depth-2 and depth-3 acceptance mass at $c=0.95$).
5. **H100 / B200 Batched Roofline & Compute-Wall Crossover**:
   - Exact crossover $B^*(N)$ on H100-SXM5 FP8 (TP=4, $L=2048$): $B^*(64) = 3.94$, $B^*(32) = 8.02$, $B^*(16) = 16.68$, $B^*(8) = 36.25$, $B^*(4) = 87.58$ ($B \cdot N \approx 252\text{--}350$ tokens); B200-SXM FP8 (TP=2) crosses ~5% earlier ($B^*(64)=3.74$, $B^*(16)=15.81$).
   - **Dead End (Large Static Tree $N=64$ under Batching)**: Regresses below $1.0\times$ AR at $B=16$ (`0.7304×`) for low $\alpha$ and at $B=32$ (`0.7819×`) for mid $\alpha$, collapsing to `0.14×–0.28×` at $B=128$.
   - **Hardware-Aware Sequoia $N^*(B)$**: Shrinks $N^*(B)$ monotonically ($64 \to 64 \to 16 \to 8 \to 4 \to 4$), sustaining **`4.99×` ($B=1$) $\to$ `3.63×` ($B=16$) $\to$ `2.95×` ($B=32$) $\to$ `2.26×` ($B=64$) $\to$ `1.78×` ($B=128$)** on H100 FP8 (mid $\alpha$, EAGLE-3).
