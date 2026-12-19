# Closed-Form Optimal Chunk-Size Tuner for Chunked Prefill

Wave 54 research lab deriving and verifying a closed-form prefix-aware optimal chunk-size tuner for fused chunked-prefill + piggybacked-decode serving ($B_d = 24$ decode streams, 8K–24K long prompts, H100 Tensor Core ridge $M_{\text{ridge}} = 576$ tokens, `45 ms` ITL SLO).

## Tested Pathways

- **`ClosedForm-PrefixAware-QuadTuner` (Novel, `[PROMISING]`)**: Solves the exact positive root of the prefix-offset quadratic attention + roofline step equation, smoothly tapering $C^*(P, B_d)$ as prefix $P$ grows.
- **`RidgePinned-SlackAware-Tuner` (Novel, `[PROMISING]`)**: Fast $O(1)$ linearized upper-bound tuner pinning chunk size above the Tensor Core ridge whenever SLO slack permits.
- **`Fixed-Large-Chunk-2048` (`[NOT PROMISING]`)**: Violates the `45 ms` ITL SLO on `96.5%` of steps once prefix offset $P$ grows.
- **`Fixed-Tiny-Chunk-128` (`[NOT PROMISING]`)**: Starves Tensor Cores (`26.3%` utilization) and inflates prefill TTFT `3.75x`.
- **`NonChunked-Atomic-Prefill` (`[NOT PROMISING]`)**: Causes `961.9 ms` p99 ITL head-of-line blocking (`100.0%` SLO violations).

## Headline Quantitative Results (16 Prompts 8K–24K, $B_d=24$, ITL SLO=45 ms, Seed 42)

| Tuner | Mean TTFT | p99 ITL | ITL Jitter (Std) | ITL Viol % | Mean TC Util |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ClosedForm-PrefixAware-QuadTuner` | **743.8 ms** | **44.5 ms** | **4.35 ms** | **0.0%** | **97.5%** |
| `RidgePinned-SlackAware-Tuner` | 749.4 ms | **43.0 ms** | **3.14 ms** | **0.0%** | **98.3%** |
| `Fixed-Large-Chunk-2048` | 679.7 ms | 113.7 ms | 20.12 ms | 96.5% | 99.1% |
| `Fixed-Tiny-Chunk-128` | 2,792.8 ms | 23.2 ms | 1.20 ms | 0.0% | 26.3% |
| `NonChunked-Atomic-Prefill` | 621.4 ms | 961.9 ms | 218.10 ms | 100.0% | 100.0% |

## Reproduction

```bash
python3 long-prefill-chunk-size-tuner/verify.py
pytest -q long-prefill-chunk-size-tuner/tests/
/usr/bin/lean long-prefill-chunk-size-tuner/proofs.lean
```
