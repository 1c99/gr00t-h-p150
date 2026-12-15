"""Freeze the device gates, once, from both profiles' first green p150 runs (rule in tt_gr00t_h/gates.py). Refuses to
run when a gates file exists: a frozen threshold never moves.

    python code/scripts/freeze_gates.py --evidence packaging/evidence/p150 --commit <sha>

reads, for each profile P in (accurate, fast): stages.isolated.P.json, stages.chained.P.json (stage_device.py) and
e2e.P.json (e2e_device.py). Stage gates are per profile, from the gate split. End-to-end gates are shared by both
profiles: each threshold comes from the worse profile's gate-split value, and held-out rows reuse it, or keep the
threshold of their own values where that one is stricter (gates.heldout_threshold).

    python code/scripts/freeze_gates.py --retighten-heldout --commit <sha>

applies that held-out rule to a frozen end-to-end gates file whose held-out rows were frozen from the held-out run.
It only ever tightens a threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tt_gr00t_h import gates, stage_check

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("accurate", "fast")
E2E_METRICS = ("actions_used_pcc", "actions_used_nrmse", "psm1_pos_mm_max", "psm1_rot_deg_max",
               "psm1_gripper_abs_max", "psm2_gripper_abs_max")


def gate_obs(report: dict) -> dict:
    return {k: v for k, v in report["observations"].items() if k.startswith("gate")}


NOTE = ("Device end to end through Gr00tH.__call__ (camera frame, raw state, instruction, golden noise) against the "
        "upstream fp32 CPU goldens; each metric is the worst observation of the split. Each gate-split threshold comes "
        "from the worse profile's gate-split value at the first green p150 run (tt_gr00t_h/gates.py rule); a held-out "
        "row reuses it, or keeps the threshold of its own value_at_freeze where that is stricter. value_at_freeze is "
        "the worse profile's value on that split. Never loosen.")


def retighten_heldout(eg: dict, now: str, commit: str) -> dict:
    rows = eg["gates"]
    for key, r in rows.items():
        if key.startswith("heldout."):
            new = gates.heldout_threshold(r["metric"], rows[f"gate.{r['metric']}"]["threshold"], r["value_at_freeze"])
            if new != r["threshold"]:
                assert gates.stricter(r["metric"], new, r["threshold"]) == new, key
                r.update(threshold=new, threshold_before=r["threshold"], retightened_at=now, retightened_commit=commit)
    eg["note"] = NOTE
    return eg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--retighten-heldout", action="store_true")
    a = ap.parse_args()
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if a.retighten_heldout:
        eg = retighten_heldout(gates.load(gates.E2E_GATES), now, a.commit)
        gates.E2E_GATES.write_text(json.dumps(eg, indent=1) + "\n")
        return 0
    if gates.STAGE_GATES.exists() or gates.E2E_GATES.exists():
        raise SystemExit("gates are frozen already; thresholds never move")
    ev = a.evidence.resolve()
    rel = lambda p: str(p.relative_to(ROOT))  # noqa: E731

    sg = {"rule": gates.__doc__.split("\n\n")[1], "split": "gate", "profiles": {}}
    e2e = {}
    for p in PROFILES:
        iso, ch, e = (ev / f"stages.isolated.{p}.json", ev / f"stages.chained.{p}.json", ev / f"e2e.{p}.json")
        w = stage_check.worst(gate_obs(json.loads(iso.read_text())))
        wc = stage_check.worst(gate_obs(json.loads(ch.read_text())))
        w["chained.backbone"], w["chained.actions_used"] = wc["backbone"], wc["actions_used"]
        sg["profiles"][p] = {
            "frozen_at": now, "commit": a.commit, "source": [rel(iso), rel(ch)],
            "stages": {k: {"pcc": gates.threshold("pcc", v["pcc"]), "nrmse": gates.threshold("nrmse", v["nrmse"]),
                           "pcc_at_freeze": v["pcc"], "nrmse_at_freeze": v["nrmse"]} for k, v in w.items()}}
        e2e[p] = (json.loads(e.read_text()), rel(e))

    eg = {"version": 1, "note": NOTE, "gates": {}}
    for metric in E2E_METRICS:
        pick = min if gates.is_min_metric(metric) else max
        thr = gates.threshold(metric, pick(e2e[p][0]["gate"]["worst"][metric] for p in PROFILES))
        for split in ("gate", "heldout"):
            vals = {p: e2e[p][0][split]["worst"][metric] for p in PROFILES}
            worst = pick(vals.values())
            eg["gates"][f"{split}.{metric}"] = {
                "threshold": thr if split == "gate" else gates.heldout_threshold(metric, thr, worst), "metric": metric,
                "direction": "min" if gates.is_min_metric(metric) else "max",
                "value_at_freeze": worst, "frozen_at": now, "by_profile": vals,
                "source": {p: e2e[p][1] for p in PROFILES}}
    gates.STAGE_GATES.write_text(json.dumps(sg, indent=1) + "\n")
    gates.E2E_GATES.write_text(json.dumps(eg, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
