"""Tiny YAML config loader. `cfg.cnn.lr` style access, `to_dict(cfg)` to go back."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


def _to_ns(obj: Any) -> Any:
    raise NotImplementedError("TODO: implement _to_ns")


def to_dict(obj: Any) -> Any:
    """Inverse of load_config's conversion (for saving the config next to a checkpoint)."""
    raise NotImplementedError("TODO: implement to_dict")


def load_config(path: str | Path) -> SimpleNamespace:
    """Load a YAML file into nested SimpleNamespaces.

    Paths inside the config are relative to gambit_vision/; run commands from there.
    """
    raise NotImplementedError("TODO: implement load_config")


def cfg_get(cfg: Any, dotted: str, default: Any = None) -> Any:
    """Read an optional setting, e.g. cfg_get(cfg, "cnn.backbone_lr_mult", 0.1).

    Lets new optional keys have a default without editing every YAML file.
    Works on SimpleNamespace configs and on plain dicts.
    """
    raise NotImplementedError("TODO: implement cfg_get")
