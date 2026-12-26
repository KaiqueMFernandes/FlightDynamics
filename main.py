#========================
# Author: Kaique Fernandes
# Library: FlightDynamics entry point
#========================
from include.config import CONFIG
from include.trim import TrimResult, TrimSolver


def main() -> TrimResult:
    """Run the configured trim calculation."""
    if not CONFIG.get("trimming", 0):
        raise NotImplementedError(
            "The time-domain simulation is not connected yet; set trimming: 1 "
            "to solve a steady-flight condition."
        )
    return TrimSolver(CONFIG).solve()


if __name__ == "__main__":
    trim_result = main()
    print()
