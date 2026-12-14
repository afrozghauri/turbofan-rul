"""Config loading and small shared helpers (seeding, paths)."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"

# FD002 and FD004 are flown in 6 different operating conditions (altitude,
# Mach number, throttle). FD001 and FD003 use a single condition.
MULTI_CONDITION_SUBSETS = {"FD002", "FD004"}


def load_config(path: str | Path | None = None, **overrides: Any) -> dict:
    """Read the YAML config and apply simple top-level overrides (e.g. dataset)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def n_conditions_for(cfg: dict) -> int:
    value = cfg["preprocessing"].get("n_conditions", "auto")
    if value == "auto":
        return 6 if cfg["dataset"] in MULTI_CONDITION_SUBSETS else 1
    return int(value)


def resolve(path: str | Path) -> Path:
    """Relative paths in the config are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def artifact_dir(cfg: dict) -> Path:
    out = resolve(cfg["artifacts_dir"]) / cfg["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def report_dir(cfg: dict) -> Path:
    out = resolve(cfg["reports_dir"]) / cfg["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)
