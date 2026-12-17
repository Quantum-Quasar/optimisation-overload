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
### Wave 4 Completed (5 Labs — 2026-12-18)
- `diloco-demo-comms/` — `[PROMISING]` DeMo (1D/2D ortho DCT top-$k$ + EF) beats SyncDDP (`-0.0896` to `-0.1032` nats, `5.1×–20.4×` comm cut, `14.78×` 10G WAN speedup); DiLoCo-INT8/INT4-EF (`387.8×–711.1×` comm cut, `21.12×` 10G WAN speedup) breaks the 40ms WAN RTT wall ($B^*_{\text{WAN}}=2.25\text{–}11.04$ Gbps vs $\infty$ for $H=1$). `[NOT PROMISING]` DeMo without EF (`+0.38–0.41` nats), PowerSGD without bypass/EF (`+0.29` nats), 400G IB codec overhead (`0.95×–0.96×`), stale-1 whole-model StreamingDiLoCo (`+0.42` nats).
- `dvfs-energy-pareto/` — `[PROMISING]` Phase-aware & Dual-Slack SLO-aware SM DVFS cuts J/out_tok by `25.1%–28.2%` (H100) and `29.2%` (B200) at 0% SLO loss (`40.9%` zero-latency decode headroom); exact SpecDec energy-inversion root $\alpha^*_{\text{energy}} > \alpha^*_{\text{lat}}$. `[NOT PROMISING]` Static `nvidia-smi -pl` caps (collapses H100 joint SLO `93.9% -> 9.4%`), SM underclocking past roofline ridge (`+8.44%` J/tok inversion), high-$B$/high-$K$ SpecDec (`\alpha^*_{\text{energy}}=0.838` vs DVFS-AR at $B=64, K=8$).
- `rabitq-seismic-retrieval/` — `[PROMISING]` RaBitQ 1-bit + FastScan (`0.690` pure / `1.000` rerank@100 Recall@10, `28.44×` compression, `0.0032%` bound violation) & 4-bit RaBitQ (`0.936` Recall@10 zero FP32); Seismic (`0.999` head / `0.980` tail, `70.4%` skip); MUVERA FDE (`d=1024` + rerank@50: `0.955` Recall@10, `5.69×` p50 speedup). `[NOT PROMISING]` Unrotated 1-bit on anisotropic embeddings (`0.207` Recall@10), naive MRL without rescoring (`0.030` tail), aggressive Seismic pruning (`L=40, α=0.10`), tiny `d_FDE=32` (`0.190` Recall@10).
- `vlm-token-pruning-lab/` — `[PROMISING]` Window-Novelty HF-Anchor + SIEVE (`100.0%` OCR survival) + Pre-LLM ViT-Embedding Offload (`64.0×` less host RAM than full-KV offload, `5.25 ms` Turn-2 re-prefill, `100.0%` Turn-2 BG survival, `88.1%` FLOPs cut at $R=10\%$). `[NOT PROMISING]` VisionZip pure CLS pruning (`1.0%–2.0%` OCR), irreversible FastV/SIEVE (`0.0%` Turn-2 BG at $R=10\%$), aggressive ToMe (`45.0%` OCR), naive 4-neighbor Laplacian HF anchors (`0.0%–3.0%` OCR).
- `cross-problem-verifier/` — Verified **13/13** Wave 1–3 labs (0 parity mismatches; flagged 2 CPU-contention test-budget timeouts), backfilled Wave-1 ledgers + all 13 `claim.json` contracts, and built `knowledge/COMPOSITION.md` (`2.79×–7.55×` training stack, `2.49×` latency × `5.71×` KV decode stack, and 5 explicit collision guardrails C1–C5).
