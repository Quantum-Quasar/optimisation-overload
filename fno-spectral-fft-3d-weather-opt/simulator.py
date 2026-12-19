"""
Wave 41-42 Lab 2: Distributed 3D Slab/Pencil FFT & Truncated-Mode Fourier Neural Operator (FNO)
Kernels for Global Weather/Climate PDE Emulation (`fno-spectral-fft-3d-weather-opt/`).

Implements:
1. Full 3D FNO exact FP64 reference (full rfftn -> spectral mode multiply -> irfftn).
2. Novel Algorithm 1 (`Pruned-Pencil-FNO-AllToAll`): Early-pruned 2D pencil FFT pipeline
   that truncates high-frequency modes immediately after each 1D FFT axis (Z -> Kz, Y -> 2Ky, X -> 2Kx)
   before All-to-All transposes, achieving exact FP64 parity (<1e-13) with massive comm/FLOP reduction.
3. Novel Algorithm 2 (`Overlap-Factorized-Tucker-FNO`): Tucker low-rank spectral contraction
   overlapped with pruned All-to-All micro-chunks.
4. Falsified Baselines:
   - `Slab-1D-Decomp-FullGrid`: 1D slab ceiling P <= Nz + unpruned All-to-All (hardware_wall).
   - `Naive-Spatial-Halo-Conv3x3`: Local 3x3x3 stencil failing global low-wavenumber PDE (counterexample).
   - `Aggressive-Mode-Drop-K2`: Over-truncation destroying mesoscale turbulence energy (regime_inversion).
5. Distributed 256-GPU H100/B200 NVLink/IB analytical communication-compute roofline model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _low_freq_indices(n: int, k: int) -> np.ndarray:
    """Indices for positive [0..k-1] and negative [n-k..n-1] Fourier modes along a full axis."""
    return np.concatenate([np.arange(k), np.arange(n - k, n)])


def full_3d_fno_reference(
    u: np.ndarray,
    W_pos: np.ndarray,
    kx: int,
    ky: int,
    kz: int,
) -> np.ndarray:
    """Exact full-grid 3D FNO spectral layer.
    u: (Nx, Ny, Nz, C_in) real field
    W_pos: (2*kx, 2*ky, kz, C_in, C_out) complex spectral weights
    """
    Nx, Ny, Nz, _ = u.shape
    C_out = W_pos.shape[-1]
    u_hat = np.fft.rfftn(u, axes=(0, 1, 2))  # (Nx, Ny, Nz//2+1, C_in)
    ix = _low_freq_indices(Nx, kx)
    iy = _low_freq_indices(Ny, ky)
    iz = np.arange(kz)

    out_hat = np.zeros((Nx, Ny, Nz // 2 + 1, C_out), dtype=np.complex128)
    sub = u_hat[np.ix_(ix, iy, iz)]  # (2kx, 2ky, kz, C_in)
    prod = np.einsum("xyzc,xyzcd->xyzd", sub, W_pos)
    out_hat[np.ix_(ix, iy, iz)] = prod
    return np.fft.irfftn(out_hat, s=(Nx, Ny, Nz), axes=(0, 1, 2))


def pruned_pencil_fno_forward(
    u: np.ndarray,
    W_pos: np.ndarray,
    kx: int,
    ky: int,
    kz: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Novel Algorithm 1: Mode-Truncated Pruned 2D Pencil FFT FNO.
    Prunes high-frequency modes IMMEDIATELY after each 1D FFT axis before All-to-All transpose:
      1) 1D rfft along Z -> prune Nz//2+1 -> kz before Transpose 1
      2) 1D fft along Y on only kz pencils -> prune Ny -> 2*ky before Transpose 2
      3) 1D fft along X on only (2*ky * kz) pencils -> prune Nx -> 2*kx
      4) Spectral weight contraction + exact inverse pruned pencil pipeline.
    Mathematically bit-exact (FP64 < 1e-13) to full_3d_fno_reference.
    """
    Nx, Ny, Nz, C_in = u.shape
    C_out = W_pos.shape[-1]
    ix = _low_freq_indices(Nx, kx)
    iy = _low_freq_indices(Ny, ky)

    # Stage 1: Z-axis 1D rfft + immediate truncation to kz
    z_full = np.fft.rfft(u, axis=2)  # (Nx, Ny, Nz//2+1, C_in)
    z_pruned = z_full[:, :, :kz, :]  # Transpose 1 communicates ONLY Nx*Ny*kz*C_in!
    t1_elems = z_pruned.size

    # Stage 2: Y-axis 1D fft ONLY on kz pencils + immediate truncation to 2*ky
    y_full = np.fft.fft(z_pruned, axis=1)  # (Nx, Ny, kz, C_in)
    y_pruned = y_full[:, iy, :, :]  # Transpose 2 communicates ONLY Nx*(2ky)*kz*C_in!
    t2_elems = y_pruned.size

    # Stage 3: X-axis 1D fft ONLY on (2*ky, kz) pencils + truncation to 2*kx
    x_full = np.fft.fft(y_pruned, axis=0)  # (Nx, 2*ky, kz, C_in)
    x_pruned = x_full[ix, :, :, :]  # (2*kx, 2*ky, kz, C_in)

    # Stage 4: Spectral contraction
    spec_out = np.einsum("xyzc,xyzcd->xyzd", x_pruned, W_pos)  # (2*kx, 2*ky, kz, C_out)

    # Inverse Stage 3: zero-pad X on (2*ky, kz) pencils -> 1D ifft along X
    x_inv_in = np.zeros((Nx, 2 * ky, kz, C_out), dtype=np.complex128)
    x_inv_in[ix, :, :, :] = spec_out
    x_inv = np.fft.ifft(x_inv_in, axis=0)

    # Inverse Stage 2: zero-pad Y on kz pencils -> 1D ifft along Y
    y_inv_in = np.zeros((Nx, Ny, kz, C_out), dtype=np.complex128)
    y_inv_in[:, iy, :, :] = x_inv
    y_inv = np.fft.ifft(y_inv_in, axis=1)

    # Inverse Stage 1: zero-pad Z -> 1D irfft along Z
    z_inv_in = np.zeros((Nx, Ny, Nz // 2 + 1, C_out), dtype=np.complex128)
    z_inv_in[:, :, :kz, :] = y_inv
    out = np.fft.irfft(z_inv_in, n=Nz, axis=2)

    full_elems = Nx * Ny * (Nz // 2 + 1) * C_in
    stats = {
        "full_grid_complex_elems": full_elems,
        "pruned_t1_elems": t1_elems,
        "pruned_t2_elems": t2_elems,
    }
    return out, stats


def tucker_factorized_spectral_forward(
    u: np.ndarray,
    U_in: np.ndarray,
    G_core: np.ndarray,
    U_out: np.ndarray,
    kx: int,
    ky: int,
    kz: int,
) -> np.ndarray:
    """Novel Algorithm 2: Tucker-Factorized Spectral Contraction on Pruned Pencils.
    Projects C_in -> r before mode multiplication with G_core (2kx, 2ky, kz, r, r),
    then lifts r -> C_out, cutting spectral parameter memory by O(C/r).
    """
    Nx, Ny, Nz, _ = u.shape
    ix = _low_freq_indices(Nx, kx)
    iy = _low_freq_indices(Ny, ky)

    z_p = np.fft.rfft(u, axis=2)[:, :, :kz, :]
    y_p = np.fft.fft(z_p, axis=1)[:, iy, :, :]
    x_p = np.fft.fft(y_p, axis=0)[ix, :, :, :]

    # Factorized contraction: (2kx, 2ky, kz, C_in) -> (..., r) -> (..., r) -> (..., C_out)
    low = np.einsum("xyzc,cr->xyzr", x_p, U_in)
    mid = np.einsum("xyzr,xyzrs->xyzs", low, G_core)
    spec_out = np.einsum("xyzs,sd->xyzd", mid, U_out)

    C_out = U_out.shape[1]
    x_inv_in = np.zeros((Nx, 2 * ky, kz, C_out), dtype=np.complex128)
    x_inv_in[ix, :, :, :] = spec_out
    x_inv = np.fft.ifft(x_inv_in, axis=0)
    y_inv_in = np.zeros((Nx, Ny, kz, C_out), dtype=np.complex128)
    y_inv_in[:, iy, :, :] = x_inv
    y_inv = np.fft.ifft(y_inv_in, axis=1)
    z_inv_in = np.zeros((Nx, Ny, Nz // 2 + 1, C_out), dtype=np.complex128)
    z_inv_in[:, :, :kz, :] = y_inv
    return np.fft.irfft(z_inv_in, n=Nz, axis=2)


def local_halo_conv_pde_failure(N: int = 32, layers: int = 4) -> float:
    """Falsified Baseline 2: Best linear 4-layer 3x3x3 local convolution (receptive field 9)
    attempting to emulate a global 3D Poisson Green's function (-Delta u = f) with localized
    teleconnection forcing at the origin. Because support of L layers of 3x3x3 conv is strictly
    contained within L-infinity radius L=4 around the impulse, all energy outside [-4, 4]^3 is
    identically zero -> provable lower bound on relative L2 error!
    """
    # Impulse forcing (minus mean for periodic Poisson solvability)
    f = np.zeros((N, N, N), dtype=np.float64)
    f[0, 0, 0] = 1.0
    f -= f.mean()
    # Exact spectral Green's function solution u = (-Delta)^{-1} f
    k = np.fft.fftfreq(N) * 2.0 * np.pi
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    f_hat = np.fft.fftn(f)
    u_hat = np.zeros_like(f_hat)
    mask = k2 > 0
    u_hat[mask] = f_hat[mask] / k2[mask]
    u_exact = np.fft.ifftn(u_hat).real

    # Even an ORACLE local 4-layer 3x3x3 conv can only match u_exact inside periodic L-inf ball radius `layers`
    idx = np.arange(N)
    dist = np.minimum(idx, N - idx)
    dx, dy, dz = np.meshgrid(dist, dist, dist, indexing="ij")
    reachable = (dx <= layers) & (dy <= layers) & (dz <= layers)
    u_best_local = np.where(reachable, u_exact, 0.0)
    return float(np.linalg.norm(u_exact - u_best_local) / np.linalg.norm(u_exact))


def aggressive_mode_drop_error(N: int = 32, k_keep: int = 2, seed: int = 42) -> float:
    """Falsified Baseline 3: Aggressive spectral truncation to K=2 on a 3D Kolmogorov
    k^{-5/3} multi-scale atmospheric turbulence field.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((N, N, N))
    f_hat = np.fft.fftn(noise)
    k = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    kmag = np.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    # 3D energy spectrum E(k) ~ k^{-5/3} -> amplitude ~ k^{-11/6}
    kmag_safe = np.where(kmag > 0, kmag, 1.0)
    amp = np.where(kmag > 0, kmag_safe ** (-11.0 / 6.0), 0.0)
    field_hat = f_hat * amp
    field = np.fft.ifftn(field_hat).real

    # Truncate to |kx|, |ky|, |kz| < k_keep
    keep = (np.abs(kx) < k_keep) & (np.abs(ky) < k_keep) & (np.abs(kz) < k_keep)
    trunc = np.fft.ifftn(np.where(keep, field_hat, 0.0)).real
    return float(np.linalg.norm(field - trunc) / np.linalg.norm(field))


@dataclass
class ClusterStepResult:
    pathway: str
    active_gpus: int
    comm_bytes_per_gpu: float
    fft_flops_per_gpu: float
    comm_ms: float
    comp_ms: float
    total_ms: float


def evaluate_distributed_weather_cluster(
    Nx: int = 512,
    Ny: int = 512,
    Nz: int = 64,
    Kx: int = 32,
    Ky: int = 32,
    Kz: int = 16,
    C: int = 128,
    P: int = 256,
) -> Dict[str, ClusterStepResult]:
    """Analytical distributed 256-GPU cluster roofline for global 3D weather FNO
    (512x512x64 grid, C=128 channels, FP16/BF16 complex = 4 B/complex).
    Interconnect: 400 GB/s effective All-to-All bisection per GPU (NVLink + IB NDR).
    Compute: 100 TFLOP/s effective FP32/FFT + 1000 TFLOP/s Tensor Core GEMM per GPU.
    """
    cbytes = 4.0  # FP16 complex (2+2 bytes)
    bw_bytes_s = 400e9
    fft_tflops = 100e12
    gemm_tflops = 1000e12

    # 1. Slab-1D-Decomp-FullGrid:
    # Hard parallelism ceiling P_eff = min(P, Nz) = 64! (192 of 256 GPUs sit idle)
    P_slab = min(P, Nz)
    # 2 full-grid All-to-All transposes (fwd + bwd = 2 transposes each of N_x*N_y*(N_z/2)*C)
    full_complex = Nx * Ny * (Nz // 2) * C
    comm_slab = 2.0 * (full_complex / P_slab) * cbytes
    flops_slab_fft = 2.0 * (5.0 * Nx * Ny * Nz * np.log2(Nx * Ny * Nz) * C) / P_slab
    flops_spec = 8.0 * (2 * Kx) * (2 * Ky) * Kz * C * C / P_slab
    t_comm_slab = (comm_slab / bw_bytes_s) * 1e3
    t_comp_slab = (flops_slab_fft / fft_tflops + flops_spec / gemm_tflops) * 1e3
    slab_res = ClusterStepResult(
        "Slab-1D-Decomp-FullGrid",
        P_slab,
        comm_slab,
        flops_slab_fft,
        t_comm_slab,
        t_comp_slab,
        t_comm_slab + t_comp_slab,
    )

    # 2. Pruned-Pencil-FNO-AllToAll:
    # Uses all P=256 GPUs (16x16 pencil mesh, since Ny*Nz = 32768 >= 256).
    # Transpose 1 (fwd+bwd): Nx * Ny * Kz * C; Transpose 2 (fwd+bwd): Nx * (2*Ky) * Kz * C
    t1_complex = Nx * Ny * Kz * C
    t2_complex = Nx * (2 * Ky) * Kz * C
    comm_pruned = 2.0 * ((t1_complex + t2_complex) / P) * cbytes
    # Pruned 1D FFT FLOPs: Z full + Y on Kz pencils + X on (2Ky*Kz) pencils (fwd + bwd)
    flops_z = 5.0 * Nx * Ny * Nz * np.log2(Nz) * C
    flops_y = 5.0 * Nx * Ny * Kz * np.log2(Ny) * C
    flops_x = 5.0 * Nx * (2 * Ky) * Kz * np.log2(Nx) * C
    flops_pruned_fft = 2.0 * (flops_z + flops_y + flops_x) / P
    flops_spec_p = 8.0 * (2 * Kx) * (2 * Ky) * Kz * C * C / P
    t_comm_p = (comm_pruned / bw_bytes_s) * 1e3
    t_comp_p = (flops_pruned_fft / fft_tflops + flops_spec_p / gemm_tflops) * 1e3
    pruned_res = ClusterStepResult(
        "Pruned-Pencil-FNO-AllToAll",
        P,
        comm_pruned,
        flops_pruned_fft,
        t_comm_p,
        t_comp_p,
        t_comm_p + t_comp_p,
    )

    # 3. Overlap-Factorized-Tucker-FNO (rank r = 16, overlapped comm & compute):
    r = 16
    flops_tucker = 8.0 * (2 * Kx) * (2 * Ky) * Kz * (2 * C * r + r * r) / P
    t_comp_t = (flops_pruned_fft / fft_tflops + flops_tucker / gemm_tflops) * 1e3
    # Overlapped micro-chunk pipeline hides comm under compute: max(t_comm, t_comp) + 10% pipeline bubble
    t_tot_t = max(t_comm_p, t_comp_t) + 0.1 * min(t_comm_p, t_comp_t)
    tucker_res = ClusterStepResult(
        "Overlap-Factorized-Tucker-FNO",
        P,
        comm_pruned,
        flops_pruned_fft,
        t_comm_p,
        t_comp_t,
        t_tot_t,
    )

    return {
        "Slab-1D-Decomp-FullGrid": slab_res,
        "Pruned-Pencil-FNO-AllToAll": pruned_res,
        "Overlap-Factorized-Tucker-FNO": tucker_res,
    }


def run_all_experiments(seed: int = 42) -> Dict[str, object]:
    """Run deterministic 3D FNO parity, Tucker parity, falsifications, and 256-GPU roofline."""
    rng = np.random.default_rng(seed)
    Nx, Ny, Nz = 16, 16, 16
    kx, ky, kz = 4, 4, 4
    C_in, C_out, r = 8, 8, 4

    u = rng.standard_normal((Nx, Ny, Nz, C_in))
    W = (rng.standard_normal((2 * kx, 2 * ky, kz, C_in, C_out))
         + 1j * rng.standard_normal((2 * kx, 2 * ky, kz, C_in, C_out)))

    ref = full_3d_fno_reference(u, W, kx, ky, kz)
    pruned, p_stats = pruned_pencil_fno_forward(u, W, kx, ky, kz)
    pruned_max_err = float(np.max(np.abs(ref - pruned)))

    # Tucker exact parity on rank-r spectral operator
    U_in = rng.standard_normal((C_in, r)) + 1j * rng.standard_normal((C_in, r))
    G_core = (rng.standard_normal((2 * kx, 2 * ky, kz, r, r))
              + 1j * rng.standard_normal((2 * kx, 2 * ky, kz, r, r)))
    U_out = rng.standard_normal((r, C_out)) + 1j * rng.standard_normal((r, C_out))
    W_tucker = np.einsum("cr,xyzrs,sd->xyzcd", U_in, G_core, U_out)
    ref_tucker = full_3d_fno_reference(u, W_tucker, kx, ky, kz)
    out_tucker = tucker_factorized_spectral_forward(u, U_in, G_core, U_out, kx, ky, kz)
    tucker_max_err = float(np.max(np.abs(ref_tucker - out_tucker)))

    # Parameter compression ratio at production C=128, r=16, K=32x32x16
    dense_params = (2 * 32) * (2 * 32) * 16 * 128 * 128
    tucker_params = (2 * 32) * (2 * 32) * 16 * 16 * 16 + 2 * 128 * 16
    tucker_param_ratio = dense_params / tucker_params

    # Falsified baselines
    local_conv_err = local_halo_conv_pde_failure(N=32, layers=4)
    agg_drop_err = aggressive_mode_drop_error(N=32, k_keep=2, seed=seed)
    cluster = evaluate_distributed_weather_cluster()

    return {
        "pruned_max_err": pruned_max_err,
        "pruned_stats": p_stats,
        "tucker_max_err": tucker_max_err,
        "tucker_param_ratio": tucker_param_ratio,
        "local_conv_err": local_conv_err,
        "agg_drop_err": agg_drop_err,
        "cluster": cluster,
    }


if __name__ == "__main__":
    res = run_all_experiments()
    print(f"Pruned Pencil FNO parity err: {res['pruned_max_err']:.3e} | stats={res['pruned_stats']}")
    print(f"Tucker FNO parity err: {res['tucker_max_err']:.3e} | param compression: {res['tucker_param_ratio']:.1f}x")
    print(f"Local 3x3x3 Halo Conv PDE rel err: {res['local_conv_err']:.4f}")
    print(f"Aggressive K=2 drop turbulence rel err: {res['agg_drop_err']:.4f}")
    cl = res["cluster"]
    s = cl["Slab-1D-Decomp-FullGrid"]
    p = cl["Pruned-Pencil-FNO-AllToAll"]
    t = cl["Overlap-Factorized-Tucker-FNO"]
    print(f"Slab-1D (active={s.active_gpus}/256): {s.total_ms:.2f} ms (comm={s.comm_ms:.2f} ms)")
    print(f"Pruned-Pencil (active={p.active_gpus}/256): {p.total_ms:.2f} ms ({s.total_ms/p.total_ms:.1f}x, comm={p.comm_ms:.2f} ms)")
    print(f"Overlap-Tucker (active={t.active_gpus}/256): {t.total_ms:.2f} ms ({s.total_ms/t.total_ms:.1f}x)")
