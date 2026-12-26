# FlightDynamics

A Python flight dynamics library for atmospheric properties, aerodynamic coefficients, propulsion, equations of motion, and steady-flight trim calculations.

## What it provides

- International Standard Atmosphere properties through 11 km, including temperature, pressure, density, speed of sound, Mach number, and TAS/CAS conversion
- Linear aerodynamic coefficients for lift, drag, side force, roll, pitch, and yaw
- Stability-axis to body-axis force and moment transformations
- Center-of-gravity moment corrections
- Turbofan/turboprop-style thrust scaling using throttle, velocity, and altitude
- 6-degree-of-freedom translational and rotational equations of motion
- Euler angle/axis transformations and trajectory calculations
- Bounded nonlinear trim solving for symmetric longitudinal flight

## Flight trim

Set `trimming: 1` in `config.yaml` and run:

```bash
python main.py
```

The `TrimSolver` solves three body-axis residuals:

- Longitudinal acceleration
- Vertical acceleration
- Pitch angular acceleration

It varies angle of attack, elevator deflection, and throttle while fixing sideslip, bank angle, heading behavior, and lateral controls according to the selected scenario.

Supported trim scenarios:

- `level_cruise`: sets pitch attitude equal to angle of attack, representing a steady level flight path
- `pitch_specified_climb`: uses the configured pitch angle

The bounded variables and residual tolerance are configured under `trim` in `config.yaml`. The solver returns a `TrimResult` containing the converged state, control settings, residuals, convergence status, optimizer message, and function-evaluation count.

Example:

```python
from main import main

result = main()
print(result)
print(result.converged)
print(result.alpha_deg, result.elevator_deg, result.throttle)
```

The repository includes a solved example in `output/results.yaml`. This file is a stored result example; the current entry point does not write it automatically.

## Installation

FlightDynamics requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencies:

- NumPy
- PyYAML
- SciPy

## Configuration

`config.yaml` is loaded once by `include/config.py` and contains:

- Simulation settings
- Aircraft mass, dimensions, inertia, center of gravity, and gravity
- Engine reference conditions and thrust parameters
- Aerodynamic stability derivatives
- Initial wind components
- Atmospheric altitude
- Trim scenario, airspeed, altitude, initial guess, bounds, and solver tolerance

Public angles and control deflections in the aerodynamic and trim APIs are expressed in degrees. Body angular rates are expressed in radians per second.

## Repository structure

```text
main.py                  Entry point
config.yaml              Simulation and aircraft configuration
include/
  EqM.py                 Forces, moments, acceleration, rotations, and trajectory
  aerodynamics.py        Linear aerodynamic model and force/moment calculation
  atmosphere.py          International Standard Atmosphere calculations
  propulsion.py          Engine thrust and engine moment calculation
  trim.py                Steady-flight nonlinear trim solver
  utilities.py           Euler and midpoint integration helpers
  config.py              YAML configuration loader
tests/                   Unit tests
output/results.yaml      Example trim result
.github/workflows/       Python unit-test workflow
```

## Running tests

```bash
python -m unittest discover -s tests -v
```

The test suite covers atmosphere values, TAS/CAS conversion, aerodynamic derivatives and transformations, propulsion, equations of motion, center-of-gravity corrections, and numerical utilities.

## Current limitations

- The time-domain simulation is not connected to `main.py`. Setting `trimming: 0` raises `NotImplementedError`.
- The trim implementation is for straight, symmetric longitudinal conditions with sideslip, bank, and lateral controls fixed to zero.
- Aerodynamic forces use a linear stability-derivative model.
- Atmosphere calculations cover the constant-lapse troposphere and the isothermal 11 km tropopause boundary implemented in `Atmos`.

## License

This project is licensed under the [MIT License](LICENSE).
