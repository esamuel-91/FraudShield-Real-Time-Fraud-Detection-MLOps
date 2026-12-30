"""Project-wide constants."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"
PARAMS_PATH = ROOT_DIR / "config" / "params.yaml"
SCHEMA_PATH = ROOT_DIR / "config" / "schema.yaml"
TARGET = "is_fraud"
