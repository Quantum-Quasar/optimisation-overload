# Ledger: Multi-Head Latent Attention (MLA) v2 + Cross-Layer KV-Latent Sharing
- **Directory:** `cross-layer-kv-sharing-mla-v2/`
- **Audit Section(s):** `Sec 4.2 / Sec 5.3 (Wave 29 — MLA v2 Cross-Layer KV-Latent Sharing & Dynamic Rank Allocation)`
- **Verification Contract:** `python3 cross-layer-kv-sharing-mla-v2/verify.py` (`PASS`)
- **Last Updated:** Wave 29 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`MLA-v2-DecoupledRoPE-Absorb`** | `[PROMISING]` | Exact FP64 parity vs materialized MLA (`2.498e-16` single-layer, `3.331e-16` cross-layer `S=4`); `113.78x` 128K KV compression (`512.00 -> 4.50 GiB/req`, `23` concurrent requests on B200 vs `0` MHA / `11` MLA-v1); `483.6 FLOP/B` compute-bound decode (`66.18x` vs MHA `2,199.02 -> 33.23 ms`, `133.52x` vs NaiveMat `4,436.70 ms`; H100 `69.46x`: `5,251.40 -> 75.60 ms`) | Exact (`<1e-15` FP64 parity; 10 Lean 4.36.0 theorems) | Requires decoupled RoPE head (`d_r = 64`) and fused cross-layer group execution (`S = 2..4`) so anchor latent is read once per group |
| **`DynRank-WaterFill-MLA`** | `[PROMISING]` | Exact DP over 64-dim aligned ranks (`[64..768]`) cuts total squared KV reconstruction error `3.68x` (`0.3301 -> 0.0898`) and relative Frobenius error `1.92x` (`10.16% -> 5.30%`) vs uniform rank at identical `12,288` total rank budget | Exact global DP optimum (Lean Theorems 7–8) | Gains scale with cross-layer spectral heterogeneity; reduces to uniform allocation if all layers have identical singular-value decay |
| **`CoupledRoPE-NaiveAbsorb-MLA`** | `[NOT PROMISING]` | Non-commutativity of $R_s$ and $W^{UK}$ destroys attention logits: `max_err = 6.718` (`93.1%` rel L2, `TVD = 0.284`) unrotated and `6.702` (`114.7%` rel L2, `TVD = 0.352`) with latent rotation | Exact FP64 counterexample | Position-dependent orthogonal rotation $R_s$ does not commute with $W^{UK}$; RoPE must be decoupled to absorb $W^{UK}$ |
| **`Naive-MaterializeKV-MLA`** | `[NOT PROMISING]` | Materializing multi-head `(K_c, V_c)` to HBM every decode step collapses AI to `2.11 FLOP/B` (`0.75%` B200 MFU) and takes `4,436.70 ms/step` (`133.52x` slower than `MLA-v2-DecoupledRoPE-Absorb`) | Exact HBM roofline (Lean Theorem 4) | Re-materializing `n_h = 128` heads per step forfeits MLA's decode bandwidth advantage |
| **`Uniform-StaticRank-NoShare`** | `[NOT PROMISING]` | Incurs `3.68x` higher squared reconstruction error (`10.16%` vs `5.30%` rel Frob), `2.0x` larger 128K KV cache (`9.00` vs `4.50 GiB/req`), `2.09x` lower B200 max batch (`11` vs `23`), and stays memory-bound at `241.8 FLOP/B` (`1.16x` slower decode than `S=2`) | Exact DP & roofline comparison | Wastes latent rank on fast-decay upper layers and leaves B200 decode below the `281.2 FLOP/B` ridge |

## Reusable Verified Primitives (For Other Problems)
- **`DecoupledRoPE-Absorbed-MLA` (`mla_v2_kernels.py:mla_v2_absorbed_forward`, Lean Theorems 1, 5, 6):** Exact zero-materialization MLA forward kernel absorbing $W^{UK}$ into queries and $W^{UV}$ into $W^O$ with decoupled RoPE (`2.498e-16` FP64 parity).
- **`CrossLayer-LatentShare-Group` (`mla_v2_kernels.py:cross_layer_mla_v2_group_forward`, Lean Theorems 2, 3, 10):** Multi-layer KV-latent sharing group (`S=2..4`) achieving multiplicative `113.78x` compression (`3.331e-16` FP64 parity) and lifting B200 decode into the compute-bound regime (`483.6 FLOP/B`).
- **`DynRank-WaterFill-DP` (`mla_v2_kernels.py:dynrank_waterfill_allocator`, Lean Theorems 7–8):** Exact hardware-aligned (`step = 64`) dynamic programming rank allocator cutting squared KV reconstruction error `3.68x` under heterogeneous layer spectra.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `CoupledRoPE-NaiveAbsorb-MLA` — applying RoPE directly to content keys $K_c = \operatorname{RoPE}_s(W^{UK} c_s^{KV})$ and attempting to pre-absorb $W^{UK}$ into $\operatorname{RoPE}_t(q_t)$.
  - **`breaks_at`:** At any position $s \ne 0$, $R_s W^{UK} \ne W^{UK} \tilde{R}_s$; naive absorption produces `max_err = 6.718` (`93.1%` rel L2, `TVD = 0.284`) with unrotated latents and `6.702` (`114.7%` rel L2, `TVD = 0.352`) with latent rotation.
  - **`salvage`:** Matrix absorption works with `2.498e-16` exactness the moment RoPE is decoupled into a dedicated low-dim head $k_s^R \in \mathbb{R}^{d_R}$ (`d_r = 64`).
  - **`closeness`:** Would hold only if $W^{UK}$ were restricted to commute with every 2D rotation block $R_s$ (which collapses $W^{UK}$ to block-diagonal 2x2 similarities and destroys cross-dimension compression).
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Naive-MaterializeKV-MLA` — storing compressed latents in HBM but materializing full multi-head $K^C, V^C$ to HBM during autoregressive decode.
  - **`breaks_at`:** For `n_h = 128, d_h = 128, L = 128K, B = 32`, HBM traffic explodes to `2 * 16 TiB` per step, capping AI at `2.11 FLOP/B` (`0.75%` B200 MFU) and slowing decode `133.52x` (`4,436.70` vs `33.23 ms`).
  - **`salvage`:** Materialization is acceptable during large-batch prefill where $W^{UK}, W^{UV}$ GEMMs are compute-bound and amortize across `L` queries; decode must always use absorbed mode.
  - **`closeness`:** Viable only for prefill (`q_len >= 128`) or tiny models with `n_h <= 4`.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Uniform-StaticRank-NoShare` — using identical static rank `d_c = 512` across all 64 layers with `S = 1` (no cross-layer sharing).
  - **`breaks_at`:** Wastes latent dimensions on fast-decay upper layers (`alpha = 1.75`) while starving heavy-tail early layers (`alpha = 0.65`), incurring `3.68x` higher squared reconstruction error (`10.16%` vs `5.30%` rel Frob), `2.0x` larger KV cache (`9.00` vs `4.50 GiB/req`), and `241.8 FLOP/B` memory-bound decode on B200 (`< 281.2 FLOP/B` ridge).
  - **`salvage`:** Per-layer absorbed MLA remains the building block; adding `S=2` cross-layer sharing and `DynRank-WaterFill-DP` immediately lifts B200 decode to `483.6 FLOP/B` and cuts error `3.68x`.
  - **`closeness`:** Optimal only when all layers have identical singular-value spectra and GPU HBM bandwidth ridge is `< 240 FLOP/B`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `MLA-v2-DecoupledRoPE-Absorb` (`113.78x` KV compression) with FP4 micro-scaled latent quantization (`fp8-fp4-microscaling-formats/`) for `>450x` total KV compression at 1M+ context.
- [ ] Couple `MLA-v2-DecoupledRoPE-Absorb` with `native-sparse-attn-nsa-bwd/` so sparse block selection operates directly on compressed MLA latents $c_t^{KV}$ during both prefill and decode.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2 / 5.3:** `[Empirical Note — Promising]` `MLA-v2-DecoupledRoPE-Absorb` + `DynRank-WaterFill-MLA` (`cross-layer-kv-sharing-mla-v2/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 absorption parity (`2.498e-16` single-layer, `3.331e-16` `S=4` cross-layer), `113.78x` 128K KV compression (`512.00 -> 4.50 GiB/req`, `23` concurrent B200 requests vs `0` MHA), lift B200 decode into the compute-bound regime (`483.6 FLOP/B`, `66.18x` vs MHA, `133.52x` vs NaiveMat; `69.46x` on H100), and cut squared KV reconstruction error `3.68x` (`10.16% -> 5.30%` rel Frob) at identical byte budget.
- **Section 4.2 / 5.3:** `[Empirical Note — Not Promising / Falsified]` Three MLA decode/allocation baselines are falsified in `cross-layer-kv-sharing-mla-v2/`: coupled-RoPE naive absorption (`93.1%–114.7%` rel L2 logit corruption, `TVD = 0.284–0.352`), naive KV materialization during decode (`2.11 FLOP/B`, `133.52x` slower), and uniform static rank without cross-layer sharing (`3.68x` higher squared error, `2.0x` KV footprint, memory-bound at `241.8 FLOP/B` on B200).
