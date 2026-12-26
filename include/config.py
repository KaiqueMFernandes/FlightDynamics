"""Load the project configuration once for use by the simulation modules."""

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
TRIM_PATH = Path(__file__).resolve().parent.parent / "output/results.yaml"

with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = yaml.safe_load(config_file)

with TRIM_PATH.open(encoding="utf-8") as trim_file:
    TRIM = yaml.safe_load(trim_file)

if not isinstance(CONFIG, dict):
    raise ValueError(f"Configuration in {CONFIG_PATH} must be a YAML mapping")
