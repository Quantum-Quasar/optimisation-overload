# Ledger: E8-Lattice Vector Quantization (QuIP#) & Register-LUT Decoding at 2 bpw
- **Directory:** `quip-sharp-e8-lattice-quant/`
- **Audit Section(s):** `Wave 62 — E8-Lattice Vector Quantization (QuIP#) & Register-LUT Decoding at 2 bpw`
- **Verification Contract:** `python3 quip-sharp-e8-lattice-quant/verify.py` (`PASS`), `/usr/bin/lean quip-sharp-e8-lattice-quant/proofs.lean` (`PASS`), `pytest -q quip-sharp-e8-lattice-quant/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 62 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`QuIPSharp-RHT-E8-2bit`** | `[PROMISING]` | Reduces coherence by `> 55%` and achieves `>= +5.0 dB` SQNR vs Scalar 2-bit RTN at `2.0 bpw`. | Exact RHT (`< 1e-12`); lossy 2-bit VQ | Optimal 8D sphere packing + Hadamard incoherence |
| **`E8P-RegisterLUT-256-FusedDecode`** | `[PROMISING]` | `>= +5.5 dB` vs Scalar 2-bit RTN, `>= +2.0 dB` vs No-Hadamard E8, and `> 4.0x` decode BW vs unstructured 1 MiB LUT with `4 KiB` LUT. | Exact RHT (`< 1e-12`); lossy 2-bit VQ | 256 base shells x 8 sign/parity bits fit in registers/SMEM |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 2.0 bpw, 4 KiB LUT fit, `256x` LUT reduction, and Hadamard orthogonality. | Exact (machine-checked) | Unconditional over exact arithmetic |
| **Dead End D1: `Scalar-RTN-2bit-NoRHT`** | `[NOT PROMISING]` | Trails E8P-RegisterLUT by `>= 5.5 dB` SQNR on coherent weights. | Lossy 2-bit | No incoherence rotation + suboptimal 1D scalar grid |
| **Dead End D2: `E8-Lattice-NoHadamard`** | `[NOT PROMISING]` | Trails RHT-E8P by `>= 2.0 dB` SQNR under 15x–28x coherent outliers. | Lossy 2-bit | Unrotated outlier spikes exceed 16-bit $E_8$ ball radius |
| **Dead End D3: `Unstructured-65536-LUT-GlobalMem`** | `[NOT PROMISING]` | `1 MiB` LUT spills out of L1/SMEM, dropping effective decode BW to `< 0.25x` of E8P register LUT. | Lossy 2-bit | Random-access 1 MiB table causes L2/HBM thrashing |

## Reusable Verified Primitives (For Other Problems)
- **`fwht_1d`, `rht_forward`, `rht_inverse`** (`quip-sharp-e8-lattice-quant/simulator.py`): Exact FP64 (`< 1e-12`) $O(n \log n)$ Randomized Hadamard Transform incoherence primitive.
- **`nearest_d8`, `nearest_e8`** (`quip-sharp-e8-lattice-quant/simulator.py`): Exact vectorized Conway-Sloane $E_8$ nearest-lattice-point decoder.
- **Lean 4.36.0 E8P & Hadamard Theorems (`quip-sharp-e8-lattice-quant/proofs.lean`)**: `hadamard_2x2_energy_preservation`, `e8p_lut_fits_in_4kb`, `e8_shells_up_to_10_fit_16bit`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Apply $E_8$ lattice quantization directly to coherent LLM weight matrices without Hadamard rotation.
  - **`breaks_at`:** At outlier column magnitudes `>= 15x` (`coherence > 12`), 8D blocks containing outliers exceed the 16-bit $E_8$ ball radius (`norm^2 > 12`), losing `>= 2.0 dB` SQNR vs RHT-E8P.
  - **`salvage`:** Exact Conway-Sloane `nearest_e8` decoder is directly reused after RHT.
  - **`closeness`:** Works only on already-isotropic Gaussian matrices (`coherence < 4.5`); add RHT incoherence processing.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Store an unstructured 16-bit VQ codebook (`65,536 x 8 x 2 B = 1 MiB`) in GPU memory for 2 bpw decoding.
  - **`breaks_at`:** `1 MiB` exceeds GPU per-SM register/SMEM capacity (`228–256 KiB`), spilling into L2/HBM random reads and cutting effective decode throughput by `> 4.1x` (`< 0.25x` of E8P).
  - **`salvage`:** 16-bit index rate (`2.0 bpw`) is sound once factorized by lattice symmetries.
  - **`closeness`:** Factorize the 65,536 codebook via 8 sign/parity bits into a 256-entry `4 KiB` register-resident LUT (`E8P-RegisterLUT-256-FusedDecode`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `E8P-RegisterLUT-256-FusedDecode` warp-shuffle register lookups with Blackwell `tcgen05` FP16/BF16 Tensor Core MMA tiles.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 62 (QuIP# E8 Lattice 2 bpw):** `[Empirical Note — Promising]` `QuIPSharp-RHT-E8-2bit` and `E8P-RegisterLUT-256-FusedDecode` achieve `>= +5.5 dB` SQNR over scalar 2-bit RTN and `> 4.0x` decode throughput over unstructured 1 MiB LUTs using a `4 KiB` register-resident LUT, backed by 10 Lean 4.36.0 proofs (`quip-sharp-e8-lattice-quant/`).
- **Wave 62:** `[Empirical Note — Not Promising / Falsified]` Unrotated $E_8$ (`>= 2.0 dB` SQNR loss on coherent weights) and unstructured 1 MiB VQ LUTs (`< 0.25x` throughput) are falsified (`quip-sharp-e8-lattice-quant/`).
