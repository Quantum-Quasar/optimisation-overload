# Frontier Board (`optimisation-overload`)
*(Tracks active waves, verified labs, and open frontier reductions across the audit.)*

## Active Wave 4 (Spawning Now — 5 Parallel Subagents)
- [ ] `diloco-demo-comms/` — Low-communication & geo-distributed training (DiLoCo vs. DeMo vs. PowerSGD)
- [ ] `dvfs-energy-pareto/` — SLO-aware DVFS, kernel-level frequency scaling & speculative-decoding Joules/token accounting
- [ ] `rabitq-seismic-retrieval/` — RaBitQ provable-bound quantization vs. MRL+binary vs. Seismic LSR vs. MUVERA FDE
- [ ] `vlm-token-pruning-lab/` — VLM visual token pruning (FastV vs. VisionZip vs. SIEVE vs. ToMe) under OCR & multi-turn VQA stress
- [ ] `cross-problem-verifier/` — Independent verification contract runner (`claim.json`), backfill ledgers for Labs 1–3, & `knowledge/COMPOSITION.md`

## Completed Labs (13)
- [x] `engram-cpu-benchmark/` (Loop 2)
- [x] `fused-topp-xgrammar/` (Loop 2)
- [x] `gemmini-subarray-dequant/` (Loop 2)
- [x] `hybrid-wand-bounds/` (Loop 2 — AVX-512 C++ 40×–115× speedup, 0 false skips)
- [x] `mxfp4-hadamard-training/` (Loop 2 — NVFP4 & 2D-W Dual-Had `+0.34%–0.35%` vs BF16)
- [x] `muon-vs-adamw-opt/` (Loop 1 — Polar-Express 3-step `2.10×` wall-clock; Int8 Muon `7.53×` less memory)
- [x] `kv-eviction-quant-lab/` (Loop 1 — Zero-extra-metadata KIVI+Quest `5.71×` cap & `+96.1%` BW)
- [x] `trellis-rate-distortion/` (Loop 1 — C++ L=8 bitshift TCQ `K_eff=3.796`; 2-bit small-model trap 20/20)
- [x] `mpk-megakernel-sched/` (Loop 1 — H100 `R*=184` spill cliff; exact DP bucketizer `11.2%` waste)
- [x] `agentic-cache-speculation/` (Loop 1 — Exact compaction `R*`, bounded P2C routing, unified `1.48×` p99)
- [x] `dualpipe-zbv-scheduler/` (Loop 1 — `DualPipeV` `1.33×–1.44×` MoE; Big-M MILP dead end $M\ge 12$)
- [x] `video-sparse-attn-lab/` (Loop 1 — `Hybrid-STA/Radial+DualRep` `16.9×` re-entry L2 cut at `3.81×` FLOPs)
- [x] `rlvr-rollout-scheduling/` (Loop 1 — EAGLE-3 `2.44×–2.51×` exact; StreamRL `2.07×–2.41×`; $	au\in[4,8]$ cliff)
