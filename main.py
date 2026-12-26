#========================
# Author: Kaique Fernandes
# Library: FlightDynamics entry point
#========================
from include.config import CONFIG, TRIM
from include.trim import TrimResult, TrimSolver
from include.sim import TimeSim


def main() -> TrimResult | dict[str, object]:
    """Run trim calculation or the configured time-domain simulation."""
    if CONFIG.get("trimming") == 1:
        return TrimSolver(CONFIG).solve()

    elif CONFIG.get("trimming") == 0:
        return TimeSim(TRIM, CONFIG).run_sim()

    else:
        raise ValueError(
            "trimming must be 1 or 0"
        )

if __name__ == "__main__":
    result = main()
    print()
