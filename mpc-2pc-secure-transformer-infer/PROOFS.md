# Mathematical Proofs: 2PC Beaver-Triple & Garbled-Circuit Hybrid Transformer Inference

All algebraic exactness, communication reduction, and WAN round-complexity theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exactness of 2PC Secret Sharing & Matrix Beaver Triples
- **Additive Secret Sharing (`additive_share_reconstruct`)**: Over $\mathbb{Z}_M$ ($M = 2^{64}$), splitting $x$ into $(x_0, x_1 = (x + M - x_0 \bmod M) \bmod M)$ guarantees $(x_0 + x_1) \bmod M = x \bmod M$ with zero integer error.
- **Beaver Multiplication Identity (`beaver_triple_exact_int`)**: For correlated triple $c = a \cdot b$ and opened masks $e = x - a$, $f = y - b$, local evaluation $c + e b + a f + e f$ equals $x y$ identically over $\mathbb{Z}$ (and hence modulo $2^{64}$ and over matrix rings).

## 2. Communication & Round Reductions
- **Matrix vs. Scalar Beaver (`matrix_beaver_strictly_less_than_scalar`, `matrix_beaver_256dim_over_100x`)**: For $(m \times k) \cdot (k \times n)$ matrix multiplication with $m, n \ge 2$, Matrix Beaver online elements $m k + k n$ is strictly less than scalar Beaver $2 m k n$ (and $> 100\times$ smaller at $m=64, k=n=256$).
- **Fused QKV Projection (`qkv_input_reuse_exact_3x`, `qkv_fusion_saves_two_rounds_per_layer`)**: Sharing the single masked input opening $E = X - A$ across Q, K, and V cuts input-opening volume by $3\times$ and saves $2L$ WAN rounds across $L$ layers.
- **WAN Latency & Round Lower Bound (`wan_latency_strict_monotone_rounds`, `hybrid_beats_gmw_5x_12layers`, `sequential_transformer_round_lower_bound`)**: For $\text{RTT} > 0$, WAN latency is strictly monotone in interaction rounds; constant-round GC/FSS cuts 12-layer rounds from $756$ (GMW) to $132$ ($5.73\times$ reduction).
