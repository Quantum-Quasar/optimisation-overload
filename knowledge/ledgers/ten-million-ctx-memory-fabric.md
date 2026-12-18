# Ledger: Unified 10M+ Context Hierarchical Memory Fabric (HBM4-PIM × CXL 3.1 × ZNS NVMe)
- **Directory:** `ten-million-ctx-memory-fabric/`
- **Audit Section(s):** `Sec 4.2 / Sec 5.3 (Wave 25 — 2028+ Frontier #4)`
- **Verification Contract:** `python3 ten-million-ctx-memory-fabric/verify.py` (`PASS`)
- **Last Updated:** Wave 25 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`OmniTier-10M-Fabric + HysteresisGate-4T`** | `[PROMISING]` | Sub-ms 10M p99 ITL overhead: `0.314–0.316 ms` (`0.810 ms` AdversarialDrift) on 671B-MoE-MLA (1 GPU, 100% sub-ms) & `0.669–0.726 ms` on 70B-GQA8 (2 GPUs, 9x fewer than 18-GPU HBM-only); exact `WAF = 1.000`, `BI = 0.00 GB`, `open_zones <= 14`, `6.10x` cheaper than HBM-only 70B (`$5.86` vs `$35.75/1M tok`) | Exact PIM admissibility (`0` violations) & FP64 gather (`1.665e-16 < 1e-13`); 0 conservation violations; 10 Lean 4.36.0 theorems | Breaks sub-ms on uncompressed 70B-GQA8 (`2.474 ms`) only when one-shot cold ZNS scans exceed `>6.1` pages/step (MLA stays sub-ms at `0.810 ms`); crossover vs HBM-only is `~1.5M` tokens |
| **`HysteresisGate-4T` (vs `OmniTier-NoHysteresis` Ablation)** | `[PROMISING]` | Cuts migration amplification `3.25x–3.50x` (`4.45x–4.59x -> 1.31x–1.37x` 70B; `3.67x–3.74x -> 1.31x–1.37x` 671B), slashing 70B p99 `3.25x` RepoAgent (`2.361 -> 0.726 ms`), `3.76x` EnterpriseRAG (`2.518 -> 0.669 ms`), `67.5x` AdversarialDrift (`167.04 -> 2.474 ms`), and 671B AdversarialDrift `2.02x` (`1.638 -> 0.810 ms`) | Exact (`0` evictions on Direct-Bypass; Lean Theorem 8 & 10b) | Requires `D_min = 8` dwell window + reuse thresholds (`tau_HBM = 2.6`, `tau_C2C = 1.7`) so one-shot cold scans bypass HBM4 |
| **`HBM-Only-10M`** | `[NOT PROMISING]` | Requires `18` Rubin-HBM4 GPUs (`>16` GPUs OOM wall) per single 10M 70B-GQA8 request (`3,276.8 GB` KV vs `192 GB/GPU`); `6.10x` higher cost (`$35.75/1M` vs `$5.86/1M`) | Exact (Lean Theorem 2) | Only cost-competitive below `~1.5M` tokens on 70B-GQA8 where KV fits on `<=2` GPUs |
| **`Naive-2Tier-HBM-ConvNVMe`** | `[NOT PROMISING]` | Suffers `384.1–1,172.4 ms` p99 overhead on 70B-GQA8 (`552.1 ms` EnterpriseRAG, `1,172.4 ms` AdversarialDrift; `>400 ms`) & `WAF = 3.550 (>3.2)`, cutting SSD life `3.55x` (`5.00 -> 1.41 yr`) and inflating cost `29.7x–115.2x` (`$174–$861/1M`) | Exact byte/WAF accounting | Unaligned random evictions trigger FTL GC storms and saturate NVMe queues |
| **`Uncoordinated-4Tier-LRU`** | `[NOT PROMISING]` | Ping-pong thrashing (`4.45x–4.59x` mig amp), `1.07–5.75 GB` CXL BI storms, mixed-stream ZNS `WAF = 2.750` + open-zone rejections; blows up 70B p99 `22.9x–203.4x` (`16.66–503.15 ms`, CXL `rho = 0.985`) & 671B p99 `20.7x–29.7x` (`9.32–16.74 ms`) | Exact 4-tier simulation | Hardware tiers alone fail without hysteresis, Direct-Bypass, RO-CXL, and ZNS segregation |
| **`Full-10M-CXL-NoPIM`** | `[NOT PROMISING]` | Saturates CXL 3.1 (`rho = 0.995`), blowing up p99 overhead to `4,189.5 ms` (671B-MoE, `13,258x` slower) and `11,865.0 ms` (2-GPU) / `25,305.0 ms` (1-GPU) on 70B-GQA8 (`16,343x` slower), costing `$2,596–$15,652/1M` | Exact roofline & Lean Theorem 3 | Dense 10M KV (`0.70–3.28 TB`) exceeds `128 GB/s` CXL link bandwidth by `>4,000x` per token |

## Reusable Verified Primitives (For Other Problems)
- **`PIM-SketchFilter` (`fabric_model.py`, Lean Theorems 3 & 4):** Bank-local INT8 Quest `(k_min, k_max)` 64-token superpage index (`128x` smaller than FP16 GQA-8 KV, `64x` smaller than MLA; `10.98–25.60 GB` at 10M tokens) with exact upper-bound admissibility (`0` violations under `±12σ` outliers) and `>600x` CXL traffic reduction at `64 TB/s`/GPU thermally-gated HBM4-PIM scan BW.
- **`HysteresisGate-4T` + `Direct-Bypass` (`simulator.py`, Lean Theorems 8 & 10b):** Dual-threshold reuse gate (`tau_HBM = 2.6`, `tau_C2C = 1.7`) + dwell-time cooldown (`D_min = 8` steps) guaranteeing `m <= floor(T / D_min)` migrations per page and `0` HBM4 evictions on one-shot cold scans.
- **`RO-BuddySlab-CXL` + `ZoneSeg-ColdKV` (`simulator.py`, Lean Theorems 5, 6, 7, 9):** Immutable sealed 64-token CXL 3.1 prefix superpages (`BI = 0.00 GB`) + `rho_max = 0.72` queueing cap + `256 KiB` ZNS-aligned `CXL-CoalesceRing` (exact `1x` match to 1 layer of a 64-token 70B-GQA8 page, `WAF = 1.0000`, `open_zones <= 14`).
- **`Sub-ms Cold-Miss Crossover Formula` (`PROOFS.md` §6):** Closed-form upper bound $m_{\text{zns}}^* = \frac{(1.0 - t_{\text{pim}}) B_{\text{zns}}}{\alpha_{\text{ov}} S_{\text{page}}}$ quantifying exact ZNS cold-miss tolerance (`14.7` pages/step for MLA vs `6.1` for 70B-GQA8).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `HBM-Only-10M` — holding the entire 10M-token KV cache resident in GPU HBM4.
  - **`breaks_at`:** `context_tokens > 1.5M` for cost parity and `16 * 192 = 3,072 GB < 3,276.8 GB` at 10M tokens on Llama-3-70B-GQA8, forcing `>= 18` Rubin-HBM4 GPUs per single request (`OOM` on `<= 16` GPUs) and `$35.75/1M tokens` (`6.10x` cost blowup).
  - **`salvage`:** HBM4 remains indispensable as Tier 0 for the `10.98–25.60 GB` PIM sketch index and active hot KV working set (`>93%` hit rate).
  - **`closeness`:** Remains viable only for short/medium contexts (`<= 1M` tokens on 70B-GQA8, `2` GPUs) or aggressive `>16x` KV compression + MLA.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Naive-2Tier-HBM-ConvNVMe` — spilling HBM4 KV directly to Conventional 14%-OP FTL NVMe without CXL 3.1, PIM filtering, or ZNS.
  - **`breaks_at`:** Random unaligned KV evictions trigger FTL GC (`WAF = 3.550 > 3.2`, SSD life `5.00 -> 1.41 yr`) and `18.5+ ms` GC read stalls, driving 70B-GQA8 p99 overhead to `384.1–1,172.4 ms` (`552.1 ms` EnterpriseRAG, `1,172.4 ms` AdversarialDrift; `>400 ms`).
  - **`salvage`:** Gen5 NVMe capacity (`30.72 TB`) is viable as Tier 3 **only** behind ZNS lifetime segregation + `CXL-CoalesceRing` (`WAF = 1.000`).
  - **`closeness`:** Would require `>10x` higher NVMe random-read BW and zero-GC FTL to approach `<10 ms`, still missing `<1 ms`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Uncoordinated-4Tier-LRU` — deploying all 4 hardware tiers (HBM4, C2C, CXL 3.1, ZNS) with standard per-tier LRU promotion, mutable shared CXL pages, and mixed-stream ZNS.
  - **`breaks_at`:** Every cold miss triggers a 4-tier promotion/demotion cascade (`4.45x–4.59x` migration amplification), `1.07–5.75 GB` CXL 3.1 BI storms, mixed-stream ZNS `WAF = 2.750` + open-zone rejections, saturating CXL (`rho = 0.985`) and inflating 70B p99 overhead `22.9x–203.4x` (`16.66–503.15 ms`).
  - **`salvage`:** The 4-tier hardware stack itself is sound; adding `HysteresisGate-4T` + `Direct-Bypass` + `RO-BuddySlab-CXL` + `ZoneSeg-ColdKV` eliminates all three failure modes.
  - **`closeness`:** Only avoids thrashing on static working sets with `<1%` cold churn (e.g., `1M` context where working set fits in HBM4+C2C).
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Full-10M-CXL-NoPIM` — streaming all non-HBM4 KV pages over `128 GB/s` CXL 3.1 per decode step without HBM4-PIM sparse sketch filtering.
  - **`breaks_at`:** `3,084.8 GB / 128 GB/s = 24.1 s` (1-GPU 70B) / `11.87 s` (2-GPU 70B) and `4.19 s` (671B-MoE) per token (`>4,000 ms` to `>25,000 ms`, `>13,000x` over sub-ms SLO).
  - **`salvage`:** CXL 3.1 pooled RAM is highly effective (`p99 rho <= 0.21`) once paired with HBM4-PIM `>600x` sparse pre-filtering.
  - **`closeness`:** Would require `>4,000 TB/s` CXL bandwidth (physically impossible on PCIe/CXL copper or optical links) to run dense 10M attention without sparse pre-filtering.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `OmniTier-10M-Fabric` to 100M-token multi-modal video+codebase KV archives with hierarchical 2-level PIM sketches (`64`-token page + `4096`-token cluster sketches).
- [ ] Co-optimize FP4 KV quantization inside Tier 2 (CXL 3.1) and Tier 3 (ZNS) to push uncompressed 70B-GQA8 `AdversarialDrift-10M` (`2.474 ms`) below `1.0 ms` on a 1-GPU slice.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2 / 5.3:** `[Empirical Note — Promising]` `OmniTier-10M-Fabric + HysteresisGate-4T` (`ten-million-ctx-memory-fabric/`, 10 Lean 4.36.0 core theorems) unifies HBM4-PIM bank-local INT8 Quest sketch filtering (`0` admissibility violations, `1.665e-16` FP64 gather parity), immutable RO CXL 3.1 BuddySlab pooling (`BI = 0.00 GB`, `rho <= 0.72`), and lifetime-segregated Gen5 ZNS archival (`WAF = 1.0000`, `open_zones <= 14`) to serve 10M-token context at `0.314–0.316 ms` p99 fabric overhead on 671B-MoE-MLA (1 GPU, `0.810 ms` adversarial) and `0.669–0.726 ms` on 70B-GQA8 (2 GPUs, `9x` fewer GPUs & `6.10x` lower `$/1M tokens` than 18-GPU HBM-only).
- **Section 4.2 / 5.3:** `[Empirical Note — Not Promising / Falsified]` Four 10M-context memory architectures are falsified in `ten-million-ctx-memory-fabric/`: HBM-only (`18` GPUs `>16` OOM wall, `$35.75/1M`), Naive 2-tier HBM+ConvNVMe (`384–1,172 ms` p99, `WAF = 3.55`), Uncoordinated 4-tier LRU (`4.5x` ping-pong thrashing, `5.75 GB` BI storms, `16.7–503 ms` p99), and Full-10M-CXL without PIM (`4,190–25,305 ms` p99).
