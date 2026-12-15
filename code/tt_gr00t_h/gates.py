"""The frozen device gates (tests/test_pcc_device.gates.json, tests/test_e2e_device.gates.json) and their verdicts.

Freezing rule (code/scripts/freeze_gates.py), from the first green p150 run of each profile:
  min-type metric (PCC)            threshold = 1 - 1.5 x (1 - worst value)
  max-type metric (NRMSE, errors)  threshold = 1.5 x worst value
Stage gates: per profile, worst value over the gate split. End-to-end gates: shared by both profiles, worst value over
the gate split and the two profiles; held-out rows reuse the gate-split threshold, or keep their own (from the held-out
values) where that one is stricter.
A threshold never moves once written (tests/test_gates_host.py pins the files against loosening).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

TESTS = Path(__file__).resolve().parent / "tests"
STAGE_GATES = TESTS / "test_pcc_device.gates.json"
E2E_GATES = TESTS / "test_e2e_device.gates.json"


def is_min_metric(name: str) -> bool:
    return name.endswith("pcc")


def threshold(name: str, worst: float) -> float:
    return 1.0 - 1.5 * (1.0 - worst) if is_min_metric(name) else 1.5 * worst


def stricter(name: str, a: float, b: float) -> float:
    return max(a, b) if is_min_metric(name) else min(a, b)


def heldout_threshold(name: str, gate_threshold: float, heldout_worst: float) -> float:
    return stricter(name, gate_threshold, threshold(name, heldout_worst))


def passes(name: str, value: float, thr: float) -> bool:
    if value is None or not math.isfinite(value):
        return False
    return value >= thr if is_min_metric(name) else value <= thr


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def stage_verdict(worst_by_group: dict, profile: str, gates: dict | None = None) -> dict[str, dict]:
    """{group: {pcc, nrmse, pcc_gate, nrmse_gate, ok}} for one profile's worst-over-observations stage values."""
    g = (gates or load(STAGE_GATES))["profiles"][profile]["stages"]
    out = {}
    for group, thr in g.items():
        v = worst_by_group.get(group)
        ok = v is not None and passes("pcc", v["pcc"], thr["pcc"]) and passes("nrmse", v["nrmse"], thr["nrmse"])
        out[group] = {**(v or {}), "pcc_gate": thr["pcc"], "nrmse_gate": thr["nrmse"], "ok": ok}
    return out


def e2e_verdict(worst: dict, split: str, gates: dict | None = None) -> dict[str, dict]:
    """{metric: {value, threshold, ok}} for one split's worst-over-observations end-to-end metrics."""
    rows = (gates or load(E2E_GATES))["gates"]
    out = {}
    for key, g in rows.items():
        sp, metric = key.split(".", 1)
        if sp != split:
            continue
        v = worst.get(metric)
        out[metric] = {"value": v, "threshold": g["threshold"], "ok": passes(metric, v, g["threshold"])}
    return out
