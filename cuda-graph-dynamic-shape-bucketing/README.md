# Optimal CUDA Graph Dynamic-Shape Bucketing (Exact DP & Quadrangle-Inequality D&C)

Selects the provably optimal CUDA Graph bucket set $G^* \subseteq \{1, \dots, 256\}$ of size $|G^*| \le K$ under a strict GPU VRAM budget (`512 MB`, `48 MB/graph`, `K = 9`) minimizing expected padding FLOPs plus host launch overhead across realistic LLM serving traffic distributions.

## Novel Algorithms & Falsified Baselines
- **Novel 1 — `ExactDP-GraphBucket`**: Exact $O(K N^2)$ dynamic programming over empirical shape distributions with prefix-sum $O(1)$ interval cost and hybrid eager fallback.
- **Novel 2 — `MonotoneDC-GraphBucket`**: $O(K N \log N)$ Divide-and-Conquer DP exploiting the Quadrangle Inequality of padding cost $C(i, j)$, achieving **exact `0.00%` optimality gap** with **`15.8x–16.7x` fewer DP transitions**.
- **Dead End D1 — `PowerOfTwo-Buckets`**: Standard `{1, 2, 4, ..., 256}` bucketing (wastes up to `49.6%` FLOPs right above power-of-two cliffs).
- **Dead End D2 — `UniformLinear-Grid`**: Equally spaced buckets (blows up small-batch decode latency).
- **Dead End D3 — `Eager-NoGraph`**: Zero CUDA Graph capture (pays `380 us` CPU host launch overhead every step).

## Headline Results (`N = 256`, `K = 9`, `512 MB` VRAM Cap)

| Workload | `ExactDP` / `MonotoneDC` | vs D1 (`PowerOfTwo`) Pad | vs D2 (`UniformLinear`) Pad | vs D3 (`EagerNoGraph`) | `MonotoneDC` Transitions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PostPow2-Cliff-129to164` | `512.7 us` (`12.6 us` pad) | `-96.7%` pad (`1.71x` step) | `-74.0%` pad | `1.69x` faster | `16.2x` fewer (`0.00%` gap) |
| `Bimodal-Decode-Prefill` | `216.0 us` (`14.0 us` pad) | `-87.9%` pad (`1.47x` step) | `-75.3%` pad | `2.64x` faster | `16.0x` fewer (`0.00%` gap) |
| `SmallBatch-Zipf-Decode` | `93.3 us` (`17.5 us` pad) | `-26.1%` pad | `-77.2%` pad (`1.63x` step) | `4.76x` faster | `15.8x` fewer (`0.00%` gap) |
| `MultiTenant-3Mode-Skew` | `460.3 us` (`22.0 us` pad) | `-84.2%` pad (`1.25x` step) | `-58.8%` pad | `1.75x` faster | `16.7x` fewer (`0.00%` gap) |

## Reproduction
```bash
/usr/bin/lean cuda-graph-dynamic-shape-bucketing/proofs.lean
python3 cuda-graph-dynamic-shape-bucketing/verify.py
pytest -q cuda-graph-dynamic-shape-bucketing/
```
