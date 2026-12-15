"""Shared fixtures of the device tests: the goldens directory, an open p150 and a built policy per profile."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def goldens_dir() -> Path:
    d = os.environ.get("GR00T_H_GOLDENS")
    if not d or not Path(d).is_dir():
        pytest.skip("GR00T_H_GOLDENS (the upstream fp32 goldens of code/scripts/make_goldens.py) not set")
    return Path(d)


def write_result(name: str, payload: dict) -> None:
    out = os.environ.get("GR00T_H_E2E_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(payload, indent=1))
