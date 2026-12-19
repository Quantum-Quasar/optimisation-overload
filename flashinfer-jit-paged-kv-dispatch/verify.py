from simulator import evaluate_dispatch, heterogeneous_batch

def main() -> None:
    d1, d2, a1, a2 = evaluate_dispatch(heterogeneous_batch())
    assert a2.effective_latency_us < a1.effective_latency_us < d2.effective_latency_us < d1.effective_latency_us
    assert a1.speedup_vs_static >= 10.0
    assert a2.speedup_vs_static >= 15.0
    assert a1.max_cta_work_tokens <= 512
    assert d1.imbalance_ratio > 4.0
    print(f"PASS: A1={a1.speedup_vs_static:.2f}x, A2={a2.speedup_vs_static:.2f}x, D1_imb={d1.imbalance_ratio:.2f}x")

if __name__ == "__main__":
    main()
