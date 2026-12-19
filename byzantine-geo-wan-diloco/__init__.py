"""byzantine-geo-wan-diloco package."""
try:
    from .algorithms import SimConfig, SimResult, WanSimResult, run_simulation, simulate_wan_wallclock
except ImportError:
    from algorithms import SimConfig, SimResult, WanSimResult, run_simulation, simulate_wan_wallclock
