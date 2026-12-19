# E8-Lattice Vector Quantization (QuIP#) with Incoherent Hadamard Processing & Register-LUT Decoding (2 bpw)

Evaluates 2.0 bits/weight $E_8$ lattice quantization paired with Randomized Hadamard Transform (RHT) incoherence processing and a 4 KiB 256-entry register-resident E8P lookup table.

## Pathways Tested
- **Novel Algorithm 1 (`QuIPSharp-RHT-E8-2bit`)**: RHT incoherence rotation + exact Conway-Sloane $E_8$ nearest-point quantization at 2.0 bpw.
- **Novel Algorithm 2 (`E8P-RegisterLUT-256-FusedDecode`)**: 256-entry 4 KiB register-LUT E8P codebook + optimal radial scale search.
- **Dead End D1 (`Scalar-RTN-2bit-NoRHT`)**: Scalar 2-bit RTN without Hadamard rotation.
- **Dead End D2 (`E8-Lattice-NoHadamard`)**: Direct $E_8$ quantization on coherent weights without RHT.
- **Dead End D3 (`Unstructured-65536-LUT-GlobalMem`)**: 1 MiB unstructured 16-bit LUT spilling out of L1/SMEM.

## Reproduction
```bash
python3 quip-sharp-e8-lattice-quant/verify.py
pytest -q quip-sharp-e8-lattice-quant/
/usr/bin/lean quip-sharp-e8-lattice-quant/proofs.lean
```
