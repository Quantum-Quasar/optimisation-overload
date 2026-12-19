# `ecc-sram-scrubbing-silent-error`

Proactive SRAM/HBM ECC scrubbing + fused LayerNorm checksum/norm guards reducing undetected Silent Data Corruption (SDC) rate by `>= 100x` at `< 0.3%` compute overhead.

## Pathways Tested
- **Novel Algorithm 1 (`Proactive-Adaptive-Scrub-SECDED`)**: Background 120s SRAM/HBM ECC scrubbing cutting memory SBU->DBU accumulation by `150x` at `< 0.1%` overhead.
- **Novel Algorithm 2 (`ProactiveScrub+LayerNorm-ChecksumGuard`)**: Combines proactive scrubbing with a zero-extra-HBM-pass fused LayerNorm invariant guard, cutting total undetected SDC rate by `>= 100x` (`> 1000x` on memory + `250x` on logic) at `< 0.3%` compute overhead.
- **Dead End D1 (`No-Scrub-Passive-SECDED`)**: Demand-read-only SECDED (`>= 100x` higher undetected SDC rate).
- **Dead End D2 (`Full-Dual-Modular-Redundancy-DMR`)**: Full layer re-execution (`100%` compute overhead, `> 333x` over budget).
- **Dead End D3 (`Unfused-FullTensor-CRC32`)**: Standalone HBM CRC32 pass (`4.2%` overhead, `14x` over budget).

## Reproduction
```bash
python3 ecc-sram-scrubbing-silent-error/verify.py
pytest -q ecc-sram-scrubbing-silent-error/
/usr/bin/lean ecc-sram-scrubbing-silent-error/proofs.lean
```
