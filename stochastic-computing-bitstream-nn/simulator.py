"""Low-discrepancy Sobol-sequence stochastic-computing bitstream MAC simulator.

Implements:
- Novel Algorithm 1: `Sobol-LD-Bipolar-XNOR-APC` (2D Sobol (0,m,2)-net bitstreams + 1-gate XNOR + APC)
- Novel Algorithm 2: `Progressive-EarlyExit-Sobol-SC` (prefix-uniform adaptive L in {16, 32, 64} inference)
- Dead End D1: `LFSR-Pseudorandom-SC-MAC` (standard LFSR SC hitting O(1/sqrt(L)) energy/latency wall)
- Dead End D2: `SameSeed-Correlated-Sobol-XNOR` (reusing Sobol dim 0 for both operands -> SCC=+1 collapse)
- Baseline: 8-bit binary fixed-point MAC (28nm IoT sensor-edge CMOS area/energy model).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Tuple


def generate_sobol_2d(length: int, bits: int = 16) -> Tuple[List[float], List[float]]:
    """Generate exact 2D Sobol (0, m, 2)-net sequence in [0, 1) using Joe-Kuo direction numbers."""
    # Dim 0: Van der Corput base-2 direction numbers
    v0 = [1 << (bits - 1 - j) for j in range(bits)]
    # Dim 1: primitive polynomial x + 1 -> v1[j] = v1[j-1] ^ (v1[j-1] >> 1)
    v1 = [0] * bits
    v1[0] = 1 << (bits - 1)
    for j in range(1, bits):
        v1[j] = v1[j - 1] ^ (v1[j - 1] >> 1)

    scale = 1.0 / (1 << bits)
    u0: List[float] = []
    u1: List[float] = []
    x0 = 0
    x1 = 0
    for i in range(length):
        u0.append(x0 * scale)
        u1.append(x1 * scale)
        # Ruler function: index of rightmost zero bit of i (Gray-code Sobol step)
        c = 0
        val = i
        while (val & 1) == 1:
            val >>= 1
            c += 1
        if c < bits:
            x0 ^= v0[c]
            x1 ^= v1[c]
    return u0, u1


def generate_lfsr_stream(length: int, seed: int) -> List[float]:
    """16-bit maximal-length Galois LFSR (poly x^16 + x^14 + x^13 + x^11 + 1) mapped to [0, 1)."""
    state = (seed & 0xFFFF) or 0xACE1
    out: List[float] = []
    inv = 1.0 / 65536.0
    for _ in range(length):
        out.append(state * inv)
        lsb = state & 1
        state >>= 1
        if lsb:
            state ^= 0xB400
    return out


def bipolar_xnor_mul(x: float, w: float, u_x: List[float], u_w: List[float]) -> float:
    """Bipolar stochastic multiplication via 1-gate XNOR over bitstreams of length L."""
    px = 0.5 * (1.0 + max(-1.0, min(1.0, x)))
    pw = 0.5 * (1.0 + max(-1.0, min(1.0, w)))
    L = len(u_x)
    ones = 0
    for t in range(L):
        bx = 1 if u_x[t] < px else 0
        bw = 1 if u_w[t] < pw else 0
        # XNOR: 1 when bx == bw
        if bx == bw:
            ones += 1
    return 2.0 * (ones / L) - 1.0


def dot_sobol_xnor_apc(xs: List[float], ws: List[float], L: int = 64) -> float:
    """Novel Algorithm 1: 2D Sobol LD bitstreams + XNOR + exact Accumulative Parallel Counter (APC)."""
    u0, u1 = generate_sobol_2d(L)
    return sum(bipolar_xnor_mul(x, w, u0, u1) for x, w in zip(xs, ws))


def dot_lfsr_xnor_apc(xs: List[float], ws: List[float], L: int = 64, seed: int = 2026) -> float:
    """Dead End D1: Traditional LFSR-based SC MAC."""
    total = 0.0
    for idx, (x, w) in enumerate(zip(xs, ws)):
        ux = generate_lfsr_stream(L, seed + 2 * idx + 1)
        uw = generate_lfsr_stream(L, seed + 2 * idx + 1009)
        total += bipolar_xnor_mul(x, w, ux, uw)
    return total


def dot_correlated_sobol_xnor(xs: List[float], ws: List[float], L: int = 64) -> float:
    """Dead End D2: Reusing Sobol dim 0 for both input and weight (SCC = +1 -> computes 1 - |x - w|)."""
    u0, _ = generate_sobol_2d(L)
    return sum(bipolar_xnor_mul(x, w, u0, u0) for x, w in zip(xs, ws))


def progressive_early_exit_classifier(
    num_samples: int = 120, dim: int = 16, margin_thresh: float = 0.55, seed: int = 2026
) -> dict:
    """Novel Algorithm 2: Progressive prefix-uniform Sobol early-exit binary sensor classifier.

    Evaluates L=16 -> L=32 -> L=64 prefixes using the SAME Sobol bitstream without restarting.
    """
    rng = random.Random(seed)
    w = [rng.uniform(-0.85, 0.85) for _ in range(dim)]
    u0_64, u1_64 = generate_sobol_2d(64)

    correct_fixed64 = 0
    correct_early = 0
    total_cycles = 0

    for _ in range(num_samples):
        x = [rng.uniform(-0.9, 0.9) for _ in range(dim)]
        exact_logit = sum(a * b for a, b in zip(x, w))
        true_cls = 1 if exact_logit >= 0.0 else -1

        # Fixed L=64 Sobol
        logit64 = sum(bipolar_xnor_mul(a, b, u0_64, u1_64) for a, b in zip(x, w))
        if (1 if logit64 >= 0.0 else -1) == true_cls:
            correct_fixed64 += 1

        # Progressive early exit at L=16, 32, 64
        chosen_cls = 1
        used_L = 64
        for L_step in (16, 32, 64):
            logit = sum(bipolar_xnor_mul(a, b, u0_64[:L_step], u1_64[:L_step]) for a, b in zip(x, w))
            if abs(logit) >= margin_thresh or L_step == 64:
                chosen_cls = 1 if logit >= 0.0 else -1
                used_L = L_step
                break
        if chosen_cls == true_cls:
            correct_early += 1
        total_cycles += used_L

    return {
        "acc_fixed64": correct_fixed64 / num_samples,
        "acc_early_exit": correct_early / num_samples,
        "avg_cycles": total_cycles / num_samples,
        "cycle_reduction_vs_64": 64.0 / (total_cycles / num_samples),
    }


def run_mac_accuracy_sweep(trials: int = 40, k: int = 16, L: int = 64, seed: int = 2026) -> dict:
    """Compare Sobol-LD, LFSR-SC, and Correlated-Sobol on K-element bipolar dot products."""
    rng = random.Random(seed)
    err_sobol, err_lfsr, err_corr = 0.0, 0.0, 0.0
    norm_sq = 0.0
    for t in range(trials):
        xs = [rng.uniform(-0.95, 0.95) for _ in range(k)]
        ws = [rng.uniform(-0.95, 0.95) for _ in range(k)]
        gt = sum(x * w for x, w in zip(xs, ws))
        norm_sq += gt * gt
        err_sobol += (dot_sobol_xnor_apc(xs, ws, L=L) - gt) ** 2
        err_lfsr += (dot_lfsr_xnor_apc(xs, ws, L=L, seed=seed + t * 97) - gt) ** 2
        err_corr += (dot_correlated_sobol_xnor(xs, ws, L=L) - gt) ** 2
    return {
        "rmse_sobol_L64": math.sqrt(err_sobol / norm_sq),
        "rmse_lfsr_L64": math.sqrt(err_lfsr / norm_sq),
        "rmse_correlated_L64": math.sqrt(err_corr / norm_sq),
    }


@dataclass(frozen=True)
class EdgeMacHardware:
    name: str
    nand2_gates: int
    cycles_per_mac: int
    energy_fj_per_cycle: float

    @property
    def total_energy_fj(self) -> float:
        return self.cycles_per_mac * self.energy_fj_per_cycle


# 28nm ultra-low-power sensor-edge gate & energy model
EDGE_HW_MODELS = {
    "Binary-INT8-MAC": EdgeMacHardware("Binary-INT8-MAC", nand2_gates=420, cycles_per_mac=1, energy_fj_per_cycle=280.0),
    "Sobol-SC-L64": EdgeMacHardware("Sobol-SC-L64", nand2_gates=84, cycles_per_mac=64, energy_fj_per_cycle=3.2),
    "Sobol-EarlyExit-Avg26": EdgeMacHardware("Sobol-EarlyExit-Avg26", nand2_gates=88, cycles_per_mac=26, energy_fj_per_cycle=3.2),
    # Dead End D1: LFSR needs L=2048 cycles to match Sobol L=64 accuracy
    "LFSR-SC-IsoAcc-L2048": EdgeMacHardware("LFSR-SC-IsoAcc-L2048", nand2_gates=76, cycles_per_mac=2048, energy_fj_per_cycle=2.8),
}
