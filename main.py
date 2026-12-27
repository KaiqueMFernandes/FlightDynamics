#========================
# Author: Kaique Fernandes
# Library: FlightDynamics entry point
#========================
from dataclasses import asdict

from include.config import CONFIG
from include.trim import TrimResult, TrimSolver
from include.sim import TimeSim
from include.plot import Plotter


def main() -> TrimResult | dict[str, object]:
    """Run trim calculation or the configured time-domain simulation."""
    if CONFIG.get("trimming") == 1:
        return TrimSolver(CONFIG).solve()

    elif CONFIG.get("trimming") == 0:
        trimmed = TrimSolver(CONFIG).solve()
        if not trimmed.converged:
            raise RuntimeError(f"Trim did not converge: {trimmed.message}")
        return TimeSim(asdict(trimmed), CONFIG).run_sim()

    else:
        raise ValueError(
            "trimming must be 1 or 0"
        )

if __name__ == "__main__":
    result = main()
    if isinstance(result, dict):
        Plotter("output").save_all(result)
