"""Common helpers: YAML/JSON IO and artifact persistence."""

import json
from pathlib import Path
from typing import Any

import joblib
import yaml


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file into a dict."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    """Write a dict as pretty JSON, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")


def save_object(path: str | Path, obj: Any) -> None:
    """Persist an object with joblib, creating parent dirs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_object(path: str | Path) -> Any:
    """Load a joblib-persisted object."""
    return joblib.load(path)
