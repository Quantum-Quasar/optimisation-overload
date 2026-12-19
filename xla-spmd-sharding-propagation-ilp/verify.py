from simulator import run_all

def main() -> None:
    d1, d2, a1, a2 = run_all()
    assert a1.total_latency_us < d1.total_latency_us and a1.total_latency_us < d2.total_latency_us
    assert a1.total_comm_mb < d2.total_comm_mb
    assert a1.speedup_vs_replicated >= 5.0
    assert a2.peak_mem_mb <= 200.0
    assert a2.total_latency_us < d2.total_latency_us
    print(f"PASS: A1={a1.total_latency_us:.2f}us ({a1.speedup_vs_replicated:.2f}x), A2_mem={a2.peak_mem_mb:.1f}MB, D2_comm={d2.total_comm_mb:.1f}MB")

if __name__ == "__main__":
    main()
