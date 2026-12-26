"""Save simulation history as CSV and PNG plots."""

import csv
from pathlib import Path

import numpy as np


class Plotter:
    def __init__(self, output_directory: str | Path = "output"):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def save_csv(self, history: dict, filename: str = "simulation_results.csv") -> Path:
        """Write one row per sample, keeping one column per history key."""
        keys = list(history)
        if not keys:
            raise ValueError("Simulation history is empty")

        sample_count = len(history[keys[0]])
        path = self.output_directory / filename
        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(keys)
            for sample_index in range(sample_count):
                row = []
                for key in keys:
                    value = np.asarray(history[key][sample_index])
                    if value.ndim == 0:
                        row.append(f"{float(value):.3f}")
                    else:
                        row.append("[" + ", ".join(f"{float(v):.3f}" for v in value.flat) + "]")
                writer.writerow(row)
        return path

    def save_plots(self, history: dict, filename_prefix: str = "simulation") -> list[Path]:
        """Save the simulation states and loads as titled PNG time plots."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter

        time_s = np.asarray(history["time_s"], dtype=float)
        formatter = FuncFormatter(
            lambda value, _: f"{value:.3f}".rstrip("0").rstrip(".")
        )
        plots = [
            ("altitude", "Altitude vs Time", "Altitude (m)", [
                ("altitude_m", "Altitude (m)"),
            ]),
            ("angles", "Aircraft Angles vs Time", "Angle (deg)", [
                ("alpha_deg", "Angle of attack (deg)"),
                ("beta_deg", "Sideslip (deg)"),
                ("euler_angles_deg", "Euler angles (phi, theta, psi) (deg)"),
            ]),
            ("velocity", "Body Velocity vs Time", "Velocity (m/s)", [
                ("body_velocities_mps", "Body velocity (u, v, w) (m/s)"),
            ]),
            ("rates", "Body Rates vs Time", "Rate (rad/s)", [
                ("body_rates_radps", "Body rates (p, q, r) (rad/s)"),
            ]),
            ("forces", "Forces vs Time", "Force (N)", [
                ("aero_forces_and_moments_N_Nm", "Aerodynamic forces (Fx, Fy, Fz) (N)", 0),
                ("thrust_force_and_moments_N_Nm", "Thrust forces (Fx, Fy, Fz) (N)", 0),
            ]),
            ("moments", "Moments vs Time", "Moment (N m)", [
                ("aero_forces_and_moments_N_Nm", "Aerodynamic moments (Mx, My, Mz) (N m)", 3),
                ("thrust_force_and_moments_N_Nm", "Thrust moments (Mx, My, Mz) (N m)", 3),
            ]),
        ]

        paths = []
        for suffix, title, y_label, series in plots:
            figure, axis = plt.subplots()
            plotted = False
            for item in series:
                key, label = item[:2]
                offset = item[2] if len(item) == 3 else None
                if key not in history:
                    continue
                values = np.asarray(history[key], dtype=float)
                if values.ndim == 1:
                    axis.plot(time_s, values, label=label)
                else:
                    components = values[:, offset:offset + 3] if offset is not None else values
                    if offset is None:
                        names = label.split("(")[1].split(")")[0].split(",")
                        prefix = ""
                    else:
                        names = ("Fx", "Fy", "Fz") if offset == 0 else ("Mx", "My", "Mz")
                        prefix = label.split(" (")[0]
                    for component, name in enumerate(names):
                        axis.plot(
                            time_s,
                            components[:, component],
                            label=f"{prefix} {name.strip()}".strip(),
                        )
                plotted = True
            if not plotted:
                plt.close(figure)
                continue

            axis.set_title(title)
            axis.set_xlabel("Time (s)")
            axis.set_ylabel(y_label)
            axis.xaxis.set_major_formatter(formatter)
            axis.yaxis.set_major_formatter(formatter)
            axis.grid(True)
            axis.legend()
            figure.tight_layout()
            path = self.output_directory / f"{filename_prefix}_{suffix}.png"
            figure.savefig(path, dpi=150)
            plt.close(figure)
            paths.append(path)
        return paths

    def save_all(self, history: dict, filename_prefix: str = "simulation") -> dict:
        csv_path = self.save_csv(history, f"{filename_prefix}_results.csv")
        plot_paths = self.save_plots(history, filename_prefix)
        return {"csv": csv_path, "plots": plot_paths}
