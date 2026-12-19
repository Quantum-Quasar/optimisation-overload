# `dft-neural-xc-functional-accel/`

Neural exchange-correlation (XC) functional & ML-interatomic potential (MLIP) neighbor-list cell-linked kernels accelerating ab initio DFT by $>1000\times$ (Wave 48–49).

## Problem Statement
Ab initio Kohn-Sham DFT scales as $O(N^3)$ in electron/atom count, limiting molecular dynamics to a few hundred atoms. Replacing or accelerating DFT with MLIPs and neural Meta-GGA XC functionals requires: (1) $O(N)$ spatial neighbor-list kernels with exact Newton-3rd-law momentum conservation and smooth cutoffs, and (2) neural XC functionals that strictly obey exact physical constraints (Uniform Electron Gas limit $F_{\text{xc}}(0,1)=1$ and Lieb-Oxford bound $F_{\text{xc}} \le 2.273$) with analytic potential derivatives.

## Pathways Tested
1. **`CellLinked-HalfShell-MLIP` (`[PROMISING]`)**: $O(N)$ 3D periodic cell-list with 13-cell forward half-shell traversal and smooth cosine cutoff. Exact FP64 parity vs. $O(N^2)$ all-pairs (`E_err=9.95e-14`, `F_err=1.77e-16`), exact momentum conservation (`|sum F|=2.12e-15`), FD force-energy parity (`9.21e-09`), `74,565x` ($N=256$) to `298,262x` ($N=512$) speedup over $O(N^3)$ KS-DFT, and `23.3x` speedup over $O(N^2)$ all-pairs at $N=2048$.
2. **`ExactConstraint-Neural-XC` (`[PROMISING]`)**: Zero-bias Meta-GGA neural XC functional with strict Lieb-Oxford ceiling (`max_F=1.3570 < 2.273`), exact UEG limit (`0.00e+00` error), and exact analytic potential derivatives (`v_rho` FD err `1.51e-09`, `v_g` FD err `7.64e-10`).
3. **`AllPairs-N2-NeighborList` (`[NOT PROMISING]`)**: $O(N^2)$ brute-force distance matrix; `23.3x` slower than cell-linked half-shell at $N=2048$.
4. **`NonConservative-DirectForce-MLP` (`[NOT PROMISING]`)**: Direct force head violates curl-free conservation (`3.203 eV` closed-loop work) and net momentum (`4.076` net force error).
5. **`HardCutoff-Unshifted-MLIP` (`[NOT PROMISING]`)**: Discontinuous step cutoff at $r_c$ causes `1293.69` FD force-energy impulse error vs. `3.94e-07` for smooth cosine cutoff.

## Reproduction
```bash
/usr/bin/lean dft-neural-xc-functional-accel/proofs.lean
python3 dft-neural-xc-functional-accel/verify.py
pytest -q dft-neural-xc-functional-accel/
```
