# `constrained-fsm-grammar-mask-zero`

**Wave 33 Research Lab:** Zero-overhead GPU-side compressed FSM/PDA token-masking for structured JSON/SQL/code decoding with exact speculative-decoding verification compatibility.

## Problem Statement
Constrained decoding (JSON schemas, SQL grammars, typed tool calls) routinely stalls GPU inference when token masks are computed on CPU via regex/parser scans over $V = 128\text{K}$ tokens and copied over PCIe. Worse, naive dense GPU mask tables consume `~2 GB` per grammar, and unconstrained speculative drafting collapses acceptance on rigid syntax states or corrupts the constrained target distribution.

## Pathways Tested
1. **`CSR-Bitset-FusedMask` (`[PROMISING]`):** Splits vocabulary into deduplicated `uint64` packed context-independent (CI) bitsets + compact CSR context-dependent (CD) stack-gated patch lists. Achieves `0` bit mismatches vs brute-force per-token validation, `113.37x` memory compression (`2000.00 MB -> 17.64 MB` at $S = 4096, V = 128\text{K}$), and `1526.5x` lower per-step masking latency (`18.370 ms -> 0.0120 ms`) with zero CPU-GPU sync stall.
2. **`SpecTree-FSM-ExactVerify` (`[PROMISING]`):** Propagates FSM/PDA states across an $M = 16$ speculative draft tree in $O(M)$ transitions (`16.0` transitions/step) and applies exact masked rejection sampling. Achieves `max TVD = 1.650e-16`, `0` grammar violations, and `0.8241` mean acceptance rate on rigid syntax states (`38.47x` higher acceptance than unconstrained drafting).
3. **`CPU-Regex-PerStep-Mask` (`[NOT PROMISING]`):** Per-step CPU regex scan over $V = 128\text{K}$ + PCIe H2D sync takes `18.370 ms/step` (`1526.5x` slower than GPU CSR-Bitset).
4. **`Unconstrained-Draft-PostFilter` (`[NOT PROMISING]`):** Unconstrained drafting collapses acceptance on rigid JSON/SQL syntax states to `0.0214` (`38.47x` lower) and leaks `0.9355` TVD when draft/target masks diverge.
5. **`Dense-State-Vocab-Table` (`[NOT PROMISING]`):** Dense `int32` `(4096, 128000)` table consumes `2000.00 MB` per grammar (`113.37x` larger than `CSR-Bitset-FusedMask`).

## Reproduction
```bash
/usr/bin/lean constrained-fsm-grammar-mask-zero/proofs.lean
python3 constrained-fsm-grammar-mask-zero/verify.py
pytest -q constrained-fsm-grammar-mask-zero/
```
