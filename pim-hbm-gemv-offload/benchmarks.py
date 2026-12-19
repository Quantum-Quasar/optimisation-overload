"""Deterministic benchmark sweeps for `pim-hbm-gemv-offload` (Wave 21)."""

from __future__ import annotations

from typing import Dict, List

from hardware_model import (
    B200_PIM,
    H100_PIM,
    AcceleratorPIMSpec,
    GEMVWorkload,
    gpu_latency_us,
    hybpim_batch_router,
    pim_striped_latency_us,
    pim_unstriped_latency_us,
)


def sweep_batch_sizes(
    spec: AcceleratorPIMSpec,
    wl: GEMVWorkload,
    batches: List[int],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for b in batches:
        t_gpu = gpu_latency_us(spec, wl, b)
        pim_s = pim_striped_latency_us(spec, wl, b, enforce_thermal_throttle=True)
        pim_u = pim_unstriped_latency_us(spec, wl, b)
        rtr = hybpim_batch_router(spec, wl, b)
        rows.append(
            {
                "batch": float(b),
                "t_gpu_us": t_gpu,
                "t_pim_striped_us": pim_s["latency_us"],
                "t_pim_unstriped_us": pim_u["latency_us"],
                "t_router_us": rtr["latency_us"],
                "pim_striped_speedup": t_gpu / pim_s["latency_us"],
                "pim_unstriped_speedup": t_gpu / pim_u["latency_us"],
                "router_speedup": rtr["speedup_vs_gpu"],
                "router_uses_pim": rtr["route"],
                "pim_power_w": rtr["pim_power_w"],
                "thermal_violated": pim_s["thermal_violated"],
            }
        )
    return rows


def find_empirical_crossover(spec: AcceleratorPIMSpec, wl: GEMVWorkload, max_b: int = 64) -> int:
    """Largest batch size B where bank-striped PIM is still strictly faster than GPU."""
    last_win = 0
    for b in range(1, max_b + 1):
        t_gpu = gpu_latency_us(spec, wl, b)
        t_pim = pim_striped_latency_us(spec, wl, b, enforce_thermal_throttle=True)["latency_us"]
        if t_pim < t_gpu:
            last_win = b
    return last_win


def run_all_benchmarks() -> Dict[str, object]:
    wl_fp16 = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=2.0)
    wl_int4 = GEMVWorkload(m_out=8192, k_in=8192, weight_bytes=0.5)
    batches = [1, 2, 4, 8, 12, 16, 32, 64, 128, 512]

    return {
        "h100_fp16_sweep": sweep_batch_sizes(H100_PIM, wl_fp16, batches),
        "h100_int4_sweep": sweep_batch_sizes(H100_PIM, wl_int4, batches),
        "b200_fp16_sweep": sweep_batch_sizes(B200_PIM, wl_fp16, batches),
        "b200_int4_sweep": sweep_batch_sizes(B200_PIM, wl_int4, batches),
        "crossovers": {
            "h100_fp16_empirical": find_empirical_crossover(H100_PIM, wl_fp16),
            "h100_fp16_analytical": H100_PIM.analytical_batch_crossover(2.0),
            "h100_int4_empirical": find_empirical_crossover(H100_PIM, wl_int4),
            "h100_int4_analytical": H100_PIM.analytical_batch_crossover(0.5),
            "b200_fp16_empirical": find_empirical_crossover(B200_PIM, wl_fp16),
            "b200_fp16_analytical": B200_PIM.analytical_batch_crossover(2.0),
            "b200_int4_empirical": find_empirical_crossover(B200_PIM, wl_int4),
            "b200_int4_analytical": B200_PIM.analytical_batch_crossover(0.5),
        },
    }


if __name__ == "__main__":
    out = run_all_benchmarks()
    print("Crossovers:", out["crossovers"])
    for key in ("h100_fp16_sweep", "b200_fp16_sweep", "h100_int4_sweep"):
        print(f"\n=== {key} ===")
        print(f"{'B':>5s} | {'GPU us':>8s} | {'PIM-S us':>8s} | {'PIM-U us':>8s} | {'Rtr us':>8s} | {'PIM-S x':>7s} | {'PIM-U x':>7s} | {'Rtr x':>6s} | {'P(W)':>6s}")
        for r in out[key]:
            print(
                f"{int(r['batch']):5d} | {r['t_gpu_us']:8.2f} | {r['t_pim_striped_us']:8.2f} | "
                f"{r['t_pim_unstriped_us']:8.2f} | {r['t_router_us']:8.2f} | "
                f"{r['pim_striped_speedup']:7.2f} | {r['pim_unstriped_speedup']:7.2f} | "
                f"{r['router_speedup']:6.2f} | {r['pim_power_w']:6.1f}"
            )
