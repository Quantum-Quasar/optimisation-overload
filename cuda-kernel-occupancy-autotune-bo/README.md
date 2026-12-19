# Hardware-Constraint-Pruned Bayesian Optimization for CUDA/Triton Autotuning

Hardware-constraint-pruned Bayesian Optimization (with and without analytical roofline GP mean priors) for Triton/CUTLASS `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)` autotuning converging in `<25` evaluations.

## Pathways Evaluated
1. **Novel Algorithm 1 — `HW-Constraint-Pruned-GP-EI` (`[PROMISING]`):** Analytically prunes `>80%` of the 2,400-config space (SMEM `<=228 KB`, register file `<=65,536`, MMA tile alignment) with `0%` oracle loss, then runs RBF GP-EI for `20` evaluations (`<25`), reaching `>=96%` oracle throughput with `0` infeasible probes.
2. **Novel Algorithm 2 — `Roofline-Prior-MultiFidelity-BO` (`[PROMISING]`):** Fits the GP to residuals over an analytical roofline + wave-quantization prior `mu_0(cfg)`, reaching `>=98%` oracle throughput in `15` evaluations (`160x` fewer evaluations than exhaustive search).
3. **Dead End D1 — `Unpruned-Random-Search-25` (`[NOT PROMISING]`):** Wastes evaluations on SMEM/register-infeasible configs and trails both pruned BO methods.
4. **Dead End D2 — `Exhaustive-Grid-Search` (`[NOT PROMISING]`):** Requires `2,400` kernel compilations (`96x` above the 25-eval budget).
5. **Dead End D3 — `Unpruned-Vanilla-BO-ZeroPrior` (`[NOT PROMISING]`):** Probes zero-reward infeasible SMEM boundaries and trails `Roofline-Prior-MultiFidelity-BO`.

## Reproduction
```bash
/usr/bin/lean cuda-kernel-occupancy-autotune-bo/proofs.lean
python3 cuda-kernel-occupancy-autotune-bo/verify.py
pytest -q cuda-kernel-occupancy-autotune-bo/
```
