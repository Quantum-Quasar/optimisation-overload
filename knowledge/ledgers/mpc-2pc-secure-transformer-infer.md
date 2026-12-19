# Ledger: 2PC Beaver-Triple & Garbled-Circuit Hybrid Private Transformer Inference
- **Directory:** `mpc-2pc-secure-transformer-infer/`
- **Audit Section(s):** Wave 49 — Private & Secure Multi-Party Inference (2PC MPC)
- **Verification Contract:** `python3 mpc-2pc-secure-transformer-infer/verify.py` (`PASS`)
- **Last Updated:** Wave 49 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `BatchedMatrixBeaverHybrid2PC`** | `[PROMISING]` | **0** $\mathbb{Z}_{2^{64}}$ ring mismatches (`2.08e-5` FP64 rel L2); **3.0x** QKV input-opening savings in 1 round; 2-round GC ReLU | Exact over $\mathbb{Z}_{2^{64}}$ | Matrix Beaver triples amortize input/weight openings while Half-Gates GC/FSS keeps nonlinearities constant-round |
| **Algo 2: `WANRoundCoalescingScheduler`** | `[PROMISING]` | **132** rounds, **196.61 MB**, **13.14 s** WAN latency (**5.73x** fewer rounds & **3.21x** faster vs F1; **98.4x** less comm & **59.4x** faster vs F2) | Exact cost model | Coalesces independent projections and selects constant-round GC/FSS over depth-$O(\log \ell)$ GMW on WAN |
| **F1: `PureGMWBooleanTransformer`** | `[NOT PROMISING]` | **756** sequential WAN rounds (**5.73x** overhead), **42.13 s** latency (**3.21x** slower) | Exact | Depth-$O(\log \ell)$ GMW comparisons stall on WAN RTT ($\ge 20\text{ ms}$) |
| **F2: `ScalarBeaverUnfusedMatmul`** | `[NOT PROMISING]` | **19,347 MB** online comm (**98.4x** blowup), **780.1 s** latency (**59.4x** slower) | Exact | Elementwise scalar Beaver triples open $2 m k n$ elements instead of $m k + k n$ |
| **F3: `PureGarbledCircuitMatmul`** | `[NOT PROMISING]` | **158.3 TB** online comm (**805,306x** blowup) | Exact | $O(m k n \ell^2 \kappa)$ garbled tables for 64-bit MACs saturate any WAN link |

## Reusable Verified Primitives (For Other Problems)
- **`FusedQKVMatrixBeaver2PC`**: Exact $\mathbb{Z}_{2^{64}}$ Matrix Beaver Triple matmul with shared input mask $E = X - A$ across Q/K/V (`fused_qkv_beaver_2pc` in `mpc-2pc-secure-transformer-infer/simulator.py`, Lean 4 `beaver_triple_exact_int`, `additive_share_reconstruct`, `matrix_beaver_strictly_less_than_scalar`).
- **`WANRoundLatencyModel`**: Additive WAN round + bandwidth protocol selector (`evaluate_transformer_2pc`, Lean 4 `wan_latency_strict_monotone_rounds`, `hybrid_beats_gmw_5x_12layers`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Evaluating Transformer nonlinearities (ReLU, GELU, Softmax, LayerNorm) with depth-$O(\log \ell)$ GMW boolean circuits over WAN.
  - **`breaks_at`:** $\text{RTT} \ge 20\text{ ms}$ (at $\text{RTT}=40\text{ ms}$, 756 rounds spend 30.2 s purely waiting on round-trips, `3.21x` slower than hybrid).
  - **`salvage`:** GMW remains viable on ultra-low-latency LAN ($< 0.5\text{ ms}$ RTT) where bandwidth dominates RTT.
  - **`closeness`:** Only competitive when $\text{RTT} < 1\text{ ms}$ and bandwidth is tightly constrained.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Using elementwise scalar Beaver triples for matrix multiplication instead of matrix Beaver triples with QKV mask reuse.
  - **`breaks_at`:** $d_{\text{model}} \ge 64$ (at $d=256$, online comm explodes `98.4x` to 19.3 GB and WAN latency degrades `59.4x`).
  - **`salvage`:** Scalar Beaver triples remain exact for elementwise Hadamard products (e.g., SwiGLU gating).
  - **`closeness`:** Only matches matrix Beaver when inner dimension $k = 1$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F3 — Evaluating linear matrix multiplications inside Yao Half-Gates Garbled Circuits to minimize rounds.
  - **`breaks_at`:** $d_{\text{model}} \ge 32$ (at $d=256, \ell=64$, garbled tables explode to 158.3 TB, `805,306x` larger than hybrid).
  - **`salvage`:** Half-Gates GC is optimal for constant-round 1D comparisons (ReLU sign bit, max-pooling) when paired with arithmetic Beaver linear layers.
  - **`closeness`:** Never viable for $\ell \ge 16$ dense GEMMs without arithmetic secret sharing.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Replace offline Beaver triple generation with Silent-OT / VOLE-based PCGs to shrink preprocessing communication.
- [ ] Extend `BatchedMatrixBeaverHybrid2PC` to quantized INT8/FP8 ring $\mathbb{Z}_{2^{16}}$ for $4\times$ lower online bytes.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 49 (2PC Private Transformer Inference):** `[Empirical Note — Promising]` `BatchedMatrixBeaverHybrid2PC` + `WANRoundCoalescingScheduler` achieves `0` $\mathbb{Z}_{2^{64}}$ ring mismatches (`2.08e-5` FP64 rel L2) while cutting 12-layer WAN rounds `5.73x` (`132` vs `756`) and WAN latency `3.21x` vs GMW and `59.4x` vs scalar Beaver (`mpc-2pc-secure-transformer-infer/`, 10 Lean 4.36.0 theorems).
