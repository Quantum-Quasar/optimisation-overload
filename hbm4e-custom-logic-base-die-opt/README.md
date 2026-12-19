# HBM4E Custom Logic Base-Die Near-Memory Reduction & Bank-Level Command Coalescing

**Lab:** `hbm4e-custom-logic-base-die-opt` (Wave 71 — Next-Gen Memory & Storage Fabrics)

## Problem Statement
HBM4E stacks replace passive DRAM base dies with a custom 3nm FinFET/GAA logic base die directly coupled to 1024 DRAM banks over a 4096 GB/s internal TSV fabric (2$\times$ the 2048 GB/s off-package I/O bus). However, naive near-memory offload fails when uncoalesced 32B requests trigger `tCCD_L` bank-group storms or when unthrottled base-die ALUs exceed the $85^\circ\text{C}$ DRAM retention cliff (forcing $2\times$ refresh and emergency thermal throttling).

## Pathways Tested
- **Novel Alg 1 (`BaseDie-TreeReduce-Coalesce`):** 256B coalesced bank bursts + XOR bank-group swizzle + 4-stage binary reduction tree on the 3nm base die.
- **Novel Alg 2 (`TSV-Pipelined-FusedRed-ThermalGuard`):** Double-buffered base-die SRAM accumulators pipelined with lookahead precharge and $\le 85^\circ\text{C}$ thermal-budget pacing.
- **Dead End D1 (`Host-Pull-NoBaseDieReduce`):** Streams all unreduced vectors across the 2048-bit off-package bus to the host GPU.
- **Dead End D2 (`Uncoalesced-Random-BankCmd`):** Uncoalesced 32B bank commands without XOR bank-group swizzling.
- **Dead End D3 (`Unthrottled-Overclock-BaseDie`):** Unthrottled 45W base-die overclock exceeding $85^\circ\text{C}$ ($t_{\text{REFI}}/2$ + thermal throttling).

## Reproduction Commands
```bash
/usr/bin/lean hbm4e-custom-logic-base-die-opt/proofs.lean
python3 hbm4e-custom-logic-base-die-opt/verify.py
pytest -q hbm4e-custom-logic-base-die-opt/
```
