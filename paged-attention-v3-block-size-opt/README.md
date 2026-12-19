# PagedAttention v3 Block Size Optimization (`paged-attention-v3-block-size-opt`)

Analytical and simulation-optimal PagedAttention KV-cache block sizing ($B \in \{8, 16, 32, 64\}$) balancing internal tail fragmentation against Hopper/Blackwell TMA vector-load efficiency and page-table overhead.

## Pathways Tested

- **Novel Algorithm 1 (`Analytical-TMA-Frag-Pareto-BOpt`)**: Closed-form Pareto selector over $B \in \{8, 16, 32, 64\}$ transitioning cleanly across short ($B^*=16$), medium ($B^*=32$), and long ($B^*=64$) regimes.
- **Novel Algorithm 2 (`Dual-Tier-Adaptive-PagePool`)**: Bulk prefix pages ($B \in \{32, 64\}$) paired with micro-page tail packing ($B_{\text{tail}} \in \{8, 16\}$), keeping fragmentation `< 2.6%` across all workloads while preserving high TMA burst efficiency on mixed Zipfian serving traffic.
- **Dead End D1 (`Static-MicroBlock-B8`)**: Low fragmentation, but collapses TMA burst efficiency (`0.56`) and quadruples page-table overhead (`>= 1.50x` slower throughput).
- **Dead End D2 (`Static-JumboBlock-B64`)**: High TMA efficiency on long sequences, but wastes `> 15%–32%` KV capacity on short chat turns.
- **Dead End D3 (`Unaligned-Arbitrary-B24`)**: Non-power-of-two tile breaks TMA 128B/256B box alignment (`1.28x` sector amplification) and bit-shift page indexing (`>= 1.60x` slower).

## Exactness & Verification

- Exact FP64 attention output parity (`< 1e-13` max abs error vs dense attention) for all $B \in \{8, 16, 32, 64\}$ and Dual-Tier mixed-size pages.
- 10 machine-checked theorems in pure Lean 4.36.0 core (`proofs.lean`, 0 `sorry`, 0 custom axioms).

## Reproduction

```bash
python3 paged-attention-v3-block-size-opt/verify.py
pytest -q paged-attention-v3-block-size-opt/
/usr/bin/lean paged-attention-v3-block-size-opt/proofs.lean
```
