# Hierarchical Multi-Tier KV Eviction (`hierarchical-kv-eviction-heavyhitter/`)

Multi-tier attention-sink + heavy-hitter + recency KV cache eviction with exact TVD & certified $L_2$ attention-output error bounds and $O(1)$ amortized/worst-case bitmask-bucketed heavy-hitter eviction.

## Pathways Tested
1. **`Tiered-SHHR-Certified-KV` (`[PROMISING]`)**: 3-tier cache ($M = M_{\text{sink}} + M_{\text{hh}} + M_{\text{rec}}$) with online certified TVD ($\operatorname{TVD} = \delta$) and $L_2$ output error bound ($\|o - \tilde{o}\|_2 \le 2\delta V_{\max}$).
2. **`O1-Bucket-HH-Evictor` (`[PROMISING]`)**: $O(1)$ worst-case/amortized 32-bucket logarithmic-quantile heavy-hitter evictor using a 32-bit `ctz` occupancy bitmask.
3. **`Naive-LinearScan-H2O` (`[NOT PROMISING]`)**: Exact $O(M)$-per-step linear scan over the heavy-hitter tier (`41.44x` higher metadata ops at $M = 512$).
4. **`SinkOnly-NoHH-Streaming` (`[NOT PROMISING]`)**: StreamingLLM-style sink + recency without heavy-hitter tier (`0.0%` distant needle recall, `TVD = 0.4902`).
5. **`SlidingWindow-NoSink-FIFO` (`[NOT PROMISING]`)**: Pure sliding window evicting attention sinks and needles (`TVD = 0.9970`, `0.30%` mass retained).

## Headline Quantitative Results (16x Compression: $L = 8192 \to M = 512$, Seed 42)
- **`Tiered-SHHR-O1`:** `TVD = 0.0287` (`97.13%` mass retained), `L2_err = 0.0779 <= cert = 0.6116`, `100.0%` needle recall, `47,092` metadata ops.
- **`Naive-LinearScan-H2O`:** `TVD = 0.0283` (`97.17%` mass retained), `100.0%` needle recall, `1,951,480` metadata ops (**`41.44x` slower** than `O1-Bucket-HH-Evictor` for only `0.0004` TVD difference).
- **`SinkOnly-NoHH-Streaming`:** `TVD = 0.4902` (`50.98%` retained), `L2_err = 2.7216`, `0.0%` needle recall.
- **`SlidingWindow-NoSink-FIFO`:** `TVD = 0.9970` (`0.30%` retained), `L2_err = 2.7999`, `0.0%` needle recall.

## Reproduction
```bash
/usr/bin/lean hierarchical-kv-eviction-heavyhitter/proofs.lean
python3 hierarchical-kv-eviction-heavyhitter/verify.py
pytest -q hierarchical-kv-eviction-heavyhitter/
```
