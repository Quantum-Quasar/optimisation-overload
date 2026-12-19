from simulator import run_all

def main() -> None:
    d1, d2, a1, a2 = run_all()
    assert a1.effective_cycles_per_tile < d1.effective_cycles_per_tile
    assert a1.effective_cycles_per_tile < d2.effective_cycles_per_tile
    assert a1.spill_penalty_cycles == 0
    assert d2.spill_penalty_cycles > 0
    assert a1.speedup_vs_sync >= 2.0
    assert a2.effective_cycles_per_tile < d1.effective_cycles_per_tile
    print(f"PASS: A1(s={a1.stages})={a1.effective_cycles_per_tile} cyc ({a1.speedup_vs_sync:.2f}x), D2_spill={d2.spill_penalty_cycles} cyc")

if __name__ == "__main__":
    main()
