"""Per-stage PCC / NRMSE on the p150 against the upstream fp32 goldens, with the frozen stage gates of
test_pcc_device.gates.json: isolated stages (vision tower, text decoder, VL norm, every DiT block and step, the
action chunk) and the chained pipeline, on all six observations.

The gates were frozen from the gate split, and the gate split must meet every one. The held-out split must meet them
too, except for the misses in HELDOUT_MISSES, recorded with their values: a recorded miss may not get worse, a new
miss fails, and a recorded miss that now passes fails until the record (and the model card) drop it."""

from __future__ import annotations

import pytest

from tt_gr00t_h.tests.device_common import goldens_dir, write_result

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

from tt_gr00t_h import gates, stage_check  # noqa: E402
from tt_gr00t_h.host.state_action import Embodiment  # noqa: E402
from tt_gr00t_h.reference.action_head import HeadWeights  # noqa: E402
from tt_gr00t_h.tt.action_head import TtActionHead  # noqa: E402
from tt_gr00t_h.tt.backbone import TtBackbone  # noqa: E402
from tt_gr00t_h.tt.device import open_p150  # noqa: E402
from tt_gr00t_h.tt.pipeline import TtPolicy  # noqa: E402
from tt_gr00t_h.tt.profiles import PROFILES  # noqa: E402
from tt_gr00t_h.weights import HEAD, Checkpoint, resolve_dirs  # noqa: E402

HELDOUT_MISSES: dict = {}  # (profile, stage group) -> the recorded held-out worst value
SLACK = 1e-6


def split_worst(iso: dict, ch: dict, split: str) -> dict:
    pick = lambda d: {k: v for k, v in d.items() if k.startswith(split)}  # noqa: E731
    w = stage_check.worst(pick(iso))
    wc = stage_check.worst(pick(ch))
    w["chained.backbone"], w["chained.actions_used"] = wc["backbone"], wc["actions_used"]
    return w


@pytest.mark.parametrize("profile", ["accurate", "fast"])
def test_stages_meet_frozen_gates(profile):
    golden = goldens_dir()
    files = sorted(golden.glob("gate_*.pt")) + sorted(golden.glob("heldout_*.pt"))
    assert len(files) == 6, files
    weights, _ = resolve_dirs()
    ckpt = Checkpoint(weights)
    emb = Embodiment.load(weights, "ucb_dvrk")
    with open_p150() as mesh:
        policy = TtPolicy(mesh, TtBackbone(mesh, ckpt, PROFILES[profile]),
                          TtActionHead(mesh, HeadWeights(ckpt.prefixed(HEAD), embodiment=emb.projector),
                                       PROFILES[profile]))
        iso = stage_check.run(policy, emb, files, "isolated")
        ch = stage_check.run(policy, emb, files, "chained")
        policy.close()
    verdict = {s: gates.stage_verdict(split_worst(iso, ch, s), profile) for s in ("gate", "heldout")}
    write_result(f"stages.{profile}", {"isolated": iso, "chained": ch, "verdict": verdict})

    bad = {k: v for k, v in verdict["gate"].items() if not v["ok"]}
    assert not bad, f"{profile} gate split: stages under their frozen gates: {bad}"

    missed = {k: v for k, v in verdict["heldout"].items() if not v["ok"]}
    known = {g: v for (p, g), v in HELDOUT_MISSES.items() if p == profile}
    assert set(missed) <= set(known), f"{profile} held-out: new misses {set(missed) - set(known)}: {missed}"
    assert set(known) <= set(missed), f"{profile} held-out: recorded misses now pass: {set(known) - set(missed)}"
    for g, rec in known.items():
        got = missed[g]
        assert got["pcc"] >= rec["pcc"] - SLACK and got["nrmse"] <= rec["nrmse"] + SLACK, (
            f"{profile} held-out {g} is worse than recorded: {got} vs {rec}")
