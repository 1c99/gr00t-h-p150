"""Markdown rows of the card's performance tables from the committed evidence, so the card numbers are regenerated, not
typed. Prints the end-to-end table rows, the per-stage table rows, the recorded compute grid and the speed table.

    python code/scripts/card_performance.py --evidence packaging/evidence --run packaging/evidence/p150/wavefive-r7-9700x

--run is one device run folder (its e2e, stages, device_tests and speed files); without it the files are read from
evidence/p150 and evidence/speed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tt_gr00t_h import gates, stage_check

E2E_ROWS = (
    ("actions_used_pcc", "Normalised action chunk PCC to the fp32 reference, worst observation", 6),
    ("actions_used_nrmse", "Normalised action chunk NRMSE (rmse / std of the reference), worst observation", 4),
    ("psm1_pos_mm_max", "PSM1 position, worst error over the 50 steps, mm", 3),
    ("psm1_rot_deg_max", "PSM1 orientation, worst error over the 50 steps, degrees", 3),
    ("psm1_gripper_abs_max", "PSM1 jaw, worst absolute error", 4),
)
STAGE_ROWS = (
    ("vision.embeds", "vision tower output (84 merged tokens)"),
    ("vision.deepstack", "deepstack features, worst of 3"),
    ("backbone", "text decoder layer 15 (from the reference vision outputs)"),
    ("vlln", "VL LayerNorm"),
    ("dit.block", "DiT, worst of 32 blocks (step 0)"),
    ("dit.out", "DiT output, worst of 4 steps"),
    ("actions_used", "action chunk (head from the reference backbone)"),
    ("chained.backbone", "chained: backbone from pixels"),
    ("chained.actions_used", "chained: action chunk from pixels"),
)


def fmt(v: float, nd: int) -> str:
    return f"{v:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--run", type=Path)
    a = ap.parse_args()
    p150 = a.run or a.evidence / "p150"
    speed = a.run / "speed" if a.run else a.evidence / "speed"
    e2e = {p: json.loads((p150 / f"e2e.{p}.json").read_text()) for p in ("fast", "accurate")}
    eg = gates.load(gates.E2E_GATES)["gates"]
    print("| eval | split | this package, fast (p150) | this package, accurate (p150) | fp32 CPU reference | N |")
    print("| --- | --- | --- | --- | --- | --- |")
    for metric, label, nd in E2E_ROWS:
        for split, name in (("gate", "gate"), ("heldout", "held-out")):
            ref = "1" if metric.endswith("pcc") else "0"
            thr = eg[f"{split}.{metric}"]["threshold"]
            cells = [fmt(e2e[p][split]["worst"][metric], nd) for p in ("fast", "accurate")]
            print(f"| {label} (gate {'>=' if metric.endswith('pcc') else '<='} {fmt(thr, nd)}) | {name} | {cells[0]} | "
                  f"{cells[1]} | {ref} | 3 |")
    print()
    sg = gates.load(gates.STAGE_GATES)["profiles"]
    print("| stage | PCC gate | fast (p150) | accurate (p150) | N |")
    print("| --- | --- | --- | --- | --- |")
    for p in ("fast", "accurate"):
        iso = json.loads((p150 / f"stages.isolated.{p}.json").read_text())["observations"]
        ch = json.loads((p150 / f"stages.chained.{p}.json").read_text())["observations"]
        w = stage_check.worst(iso)
        wc = stage_check.worst(ch)
        w["chained.backbone"], w["chained.actions_used"] = wc["backbone"], wc["actions_used"]
        sg[p]["worst"] = w
    for key, label in STAGE_ROWS:
        g = f"{sg['fast']['stages'][key]['pcc']:.6f} / {sg['accurate']['stages'][key]['pcc']:.6f}"
        cells = [f"{sg[p]['worst'][key]['pcc']:.6f}" for p in ("fast", "accurate")]
        print(f"| {label} | {g} | {cells[0]} | {cells[1]} | 6 |")
    print()
    for p in ("fast", "accurate"):
        d = json.loads((p150 / "device_tests" / "pytest" / f"device.{p}.json").read_text())
        print(f"{p}: {d['dispatch']} dispatch cores, {d['compute_grid'][0]} x {d['compute_grid'][1]} compute grid")
    print()
    for p in ("fast", "accurate"):
        f = speed / f"p150_{p}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                print(p, line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
