# UCIe 2.0 Die-to-Die Chiplet Interconnect & MoE Expert Placement

Models an 8-chiplet ($2 \times 4$) reticle-limited 2.5D advanced-package accelerator (`1000 FP8 TFLOP/s` per chiplet, `655 GB/s` per UCIe 2.0 Advanced Package link, `2 ns/hop`) executing a 64-expert SwiGLU MoE layer (`d_model=4096, d_ff=2048, top-k=2`) under Zipfian skew ($\alpha=1.2$) with pairwise co-activation affinity.

## Pathways & Headline Results ($B=128, \alpha=1.2$, Seed `42`)

| Pathway | Verdict | Layer Latency (µs) | Peak Link Load (KB) | Interconnect Energy (µJ) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`UCIe-Shoreline-CoActPlace` + `UCIe-TokenCoalesce-AllToAll`** | `[PROMISING]` | **3.2374** | **488.0** | **10.7151** | Exact FP64 parity (`0.0` err), `45` deduped transfers, `3.325×` vs Corner, `1.484×` vs Modulo, `4.177×` vs Std-Pkg |
| `Naive-ModPartition-NoDedup` (Adv Pkg) | `[NOT PROMISING]` | 4.8027 | 776.0 | 15.2044 | Scatters co-activated pairs (`1.56%` co-location), `+59.0%` higher peak link load |
| `Corner-Zipf-SkewBlind-Place` (Adv Pkg) | `[NOT PROMISING]` | 10.7632 | 1176.0 | 16.5806 | Pins hot experts on degree-2 corners, `3.325×` slower |
| `Standard-Pkg-UCIe-NoDedup` (`80 GB/s` link) | `[NOT PROMISING]` | 13.5223 | 776.0 | 30.4087 | Stalls on shoreline BW (`comm=9.95 µs`), `4.177×` slower, `2.84×` higher energy |

## Reproduction

```bash
/usr/bin/lean chiplets-ucie-die-to-die-moe/proofs.lean
python3 chiplets-ucie-die-to-die-moe/verify.py
pytest -q chiplets-ucie-die-to-die-moe/tests/
```
