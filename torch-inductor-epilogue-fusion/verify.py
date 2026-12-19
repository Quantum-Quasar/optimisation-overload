from simulator import simulate_epilogue

def main() -> None:
    d1, d2, a1, a2 = simulate_epilogue()
    assert a2.dram_bytes_mb < a1.dram_bytes_mb < d2.dram_bytes_mb < d1.dram_bytes_mb
    assert a1.dram_reduction_pct >= 65.0
    assert a2.dram_reduction_pct >= 70.0
    assert a1.num_kernels == 1 and a2.num_kernels == 1
    assert a2.total_time_us < a1.total_time_us < d2.total_time_us < d1.total_time_us
    print(f"PASS: A1={a1.dram_reduction_pct:.1f}% DRAM saved, A2={a2.dram_reduction_pct:.1f}% DRAM saved")

if __name__ == "__main__":
    main()
