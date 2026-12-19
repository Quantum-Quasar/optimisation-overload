# Formal Proofs & Derivations: `pcie7-flit-mode-p2p-dma-opt`

All 10 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. PCIe 7.0 Mandatory 256B FLIT Efficiency
Each 256-byte FLIT carries 236 bytes of TLP area, 6 bytes of DLP, and 14 bytes of FEC/CRC (`pcie7_flit_layout_256b`). Packing scattered 64B writes individually wastes 75% of every FLIT; coalescing into 1024B MPS TLPs raises FLIT payload efficiency by `> 3.6x` (`coalesced_flit_beats_64b_over_3_6x`, `mps_1024b_strictly_beats_512b_efficiency`).

## 2. Bandwidth-Delay Product (BDP) Credit-Window Bound
At 256 GB/s unidirectional wire rate (`pcie7_x16_256gbs_unidir_512gbs_bidir`) and 800 ns switch P2P RTT, the link BDP is exactly $256 \times 800 = 204{,}800$ bytes (`pcie7_bdp_800ns_is_204800`).
- Legacy 32 KB (32,768 B) posted-write credits satisfy $6 \times 32{,}768 < 204{,}800$, starving the transmitter for `> 83%` of every RTT (`legacy_32kb_credits_starve_over_6x`).
- Adaptive 256 KB (262,144 B) credits satisfy $204{,}800 < 262{,}144$, guaranteeing `0.0%` credit starvation (`adaptive_256kb_credits_cover_bdp`).

## 3. Hostless Switch P2P vs Host Root-Complex Bounce
Routing P2P directly through the PCIe Gen7 switch halves total link traffic compared to host-bounce DMA (`switch_p2p_halves_link_traffic`) and eliminates DDR5 bounce contention.
