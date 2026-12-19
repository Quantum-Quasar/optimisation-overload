# `grouped-query-attn-gqa-mqa-ratio`

Hardware-roofline optimal GQA head-grouping ratio ($G = H_q / H_{kv}$) co-design balancing KV bandwidth against Tensor Core MMA occupancy across H100, B200, and Rubin.

## Pathways Evaluated
1. **Novel Algorithm 1 — `ZeroCopy-GQA-MMA-GroupedTile`**: Packs all $G$ query heads per KV head into the MMA `M` dimension without materializing repeated KV in HBM (`< 1e-12` FP64 parity, `1x` vs `17x` KV transfer vs `repeat_interleave` at $G=8$).
2. **Novel Algorithm 2 — `Roofline-Ridge-GQA-CoDesigner`**: Selects the Pareto-optimal $G^* \in \{8, 16\}$ across H100/B200/Rubin hitting MMA occupancy and roofline knee within a strict quality budget (`>= 6.0x` faster than MHA).
3. **Dead End D1 — `MHA-NoGrouping-G1`**: Pays $8\times$–$16\times$ larger KV HBM traffic and poor MMA occupancy (`>= 6.0x` slower).
4. **Dead End D2 — `Naive-RepeatInterleave-HBM`**: Materializes `K.repeat_interleave(G)` to HBM (`17x` KV traffic at $G=8$, `>= 10.0x` slower).
5. **Dead End D3 — `Extreme-MQA-OverRidge`**: Forces $G = H_q = 64$, incurring severe quality penalty (`>= 0.35` PPL delta) for diminishing/saturated roofline returns.

## Reproduction
```bash
python3 grouped-query-attn-gqa-mqa-ratio/verify.py
pytest -q grouped-query-attn-gqa-mqa-ratio/
/usr/bin/lean grouped-query-attn-gqa-mqa-ratio/proofs.lean
```
