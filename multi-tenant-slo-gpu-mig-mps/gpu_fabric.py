"""H100-80GB SXM GPU hardware fabric, MIG slice geometry, and MPS/Time-Slicing contention model."""

from __future__ import annotations

from dataclasses import dataclass


# Exact NVIDIA H100-80GB SXM MIG profile capacities (slices, memory GB)
H100_MIG_PROFILES: dict[str, tuple[int, float]] = {
    "1g.10gb": (1, 10.0),
    "2g.20gb": (2, 20.0),
    "3g.40gb": (3, 40.0),
    "4g.40gb": (4, 40.0),
    "7g.80gb": (7, 80.0),
}


@dataclass(frozen=True)
class H100GPUFabric:
    """Physical H100-80GB SXM parameters for spatial and temporal GPU sharing."""

    total_mig_slices: int = 7
    total_hbm_gb: float = 80.0
    total_hbm_bw_gbps: float = 2800.0  # Effective HBM3 bandwidth (400 GB/s per 1g slice)
    total_compute_tflops: float = 640.0  # Effective BF16 compute
    total_l2_mb: float = 50.0

    # Temporal time-slicing parameters
    time_slice_quantum_ms: float = 20.0
    context_switch_ms: float = 1.5

    # Uncapped CUDA MPS L2 cache thrashing multiplier under heavy prefill bursts
    mps_l2_thrash_factor: float = 1.60
    mps_gated_l2_factor: float = 1.12  # Mild L2 sharing under bandwidth-throttled gate

    def slice_hbm_bw_gbps(self, slices: int) -> float:
        if not (1 <= slices <= self.total_mig_slices):
            raise ValueError(f"slices must be in [1, {self.total_mig_slices}]")
        return self.total_hbm_bw_gbps * (float(slices) / float(self.total_mig_slices))

    def slice_compute_tflops(self, slices: int) -> float:
        if not (1 <= slices <= self.total_mig_slices):
            raise ValueError(f"slices must be in [1, {self.total_mig_slices}]")
        return self.total_compute_tflops * (float(slices) / float(self.total_mig_slices))

    def validate_mig_partition(self, profile_names: list[str]) -> tuple[bool, int, float]:
        """Validate that a list of H100 MIG profiles conserves the 7-slice hardware budget."""
        total_s = 0
        total_mem = 0.0
        for name in profile_names:
            if name not in H100_MIG_PROFILES:
                raise ValueError(f"Unknown MIG profile: {name}")
            s, mem = H100_MIG_PROFILES[name]
            total_s += s
            total_mem += mem
        return (total_s <= self.total_mig_slices), total_s, total_mem

    def check_model_placement_on_mig(
        self, model_footprint_gb: float, profile_names: list[str]
    ) -> dict[str, float | int | bool]:
        """Check how many slices in a MIG partition can host `model_footprint_gb`."""
        valid, total_s, total_mem = self.validate_mig_partition(profile_names)
        assert valid, f"Invalid MIG partition exceeding 7 slices: {profile_names}"
        feasible = sum(1 for p in profile_names if H100_MIG_PROFILES[p][1] >= model_footprint_gb)
        max_slice_gb = max(H100_MIG_PROFILES[p][1] for p in profile_names)
        return {
            "model_footprint_gb": model_footprint_gb,
            "partition_slices_used": total_s,
            "partition_total_gb": total_mem,
            "max_single_slice_gb": max_slice_gb,
            "feasible_instances": feasible,
            "fits_in_partition": feasible > 0,
            "fits_unpartitioned_gpu": model_footprint_gb <= self.total_hbm_gb,
        }


def default_h100_fabric() -> H100GPUFabric:
    """Return canonical H100-80GB SXM fabric profile."""
    return H100GPUFabric()
