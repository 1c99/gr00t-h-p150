"""The frozen gates files: thresholds follow the freezing rule from their recorded values, every recorded value passes
its own threshold, and the files are byte-for-byte the frozen ones (a changed threshold fails here first)."""

from __future__ import annotations

import hashlib

import pytest

from tt_gr00t_h import gates

FROZEN_SHA256 = {
    "test_pcc_device.gates.json": "1d704bff068d5790604422a09ceb77e0710c186bbb3d7a9f43c846496de0f206",
    "test_e2e_device.gates.json": "743ef59724a514e8dd55a29dcec5a104381d60a3f9079c1122bce62e7a4ad374",
}


@pytest.mark.parametrize("path", [gates.STAGE_GATES, gates.E2E_GATES], ids=lambda p: p.name)
def test_file_is_the_frozen_one(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FROZEN_SHA256[path.name], (
        f"{path.name} changed after the freeze; thresholds never move")


def test_stage_thresholds_follow_the_rule():
    g = gates.load(gates.STAGE_GATES)
    assert set(g["profiles"]) == {"accurate", "fast"}
    for profile, row in g["profiles"].items():
        for stage, t in row["stages"].items():
            assert t["pcc"] == pytest.approx(gates.threshold("pcc", t["pcc_at_freeze"]), abs=1e-12), (profile, stage)
            assert t["nrmse"] == pytest.approx(gates.threshold("nrmse", t["nrmse_at_freeze"]), abs=1e-12), (profile, stage)
            assert gates.passes("pcc", t["pcc_at_freeze"], t["pcc"]) and gates.passes("nrmse", t["nrmse_at_freeze"], t["nrmse"])


def test_e2e_thresholds_follow_the_rule_and_cover_both_splits():
    g = gates.load(gates.E2E_GATES)
    rows = g["gates"]
    assert g["version"] == 1
    for split in ("gate", "heldout"):
        assert any(k.startswith(f"{split}.") for k in rows), split
    for key, r in rows.items():
        metric = key.split(".", 1)[1]
        assert r["direction"] == ("min" if gates.is_min_metric(metric) else "max"), key
        own = gates.threshold(metric, r["value_at_freeze"])
        want = own if key.startswith("gate.") else gates.heldout_threshold(metric, rows[f"gate.{metric}"]["threshold"],
                                                                            r["value_at_freeze"])
        assert r["threshold"] == pytest.approx(want, abs=1e-12), key
        assert gates.passes(metric, r["value_at_freeze"], r["threshold"]), key
        assert set(r["by_profile"]) == {"accurate", "fast"}, key


def test_heldout_threshold_is_never_looser_than_the_gate_split():
    rows = gates.load(gates.E2E_GATES)["gates"]
    for key, r in rows.items():
        if key.startswith("heldout."):
            metric = r["metric"]
            g = rows[f"gate.{metric}"]["threshold"]
            assert gates.stricter(metric, r["threshold"], g) == r["threshold"], key


def test_heldout_threshold_keeps_the_stricter_of_the_two():
    assert gates.heldout_threshold("actions_used_pcc", 0.9997, 0.9999) == pytest.approx(0.99985)
    assert gates.heldout_threshold("actions_used_pcc", 0.9997, 0.9990) == 0.9997
    assert gates.heldout_threshold("psm1_pos_mm_max", 1.0, 2.0) == 1.0
    assert gates.heldout_threshold("psm1_pos_mm_max", 1.0, 0.5) == pytest.approx(0.75)


def test_verdict_rejects_missing_and_nonfinite_values():
    g = {"gates": {"gate.actions_used_pcc": {"threshold": 0.999}, "gate.psm1_pos_mm_max": {"threshold": 1.0}}}
    v = gates.e2e_verdict({"actions_used_pcc": float("nan")}, "gate", g)
    assert not v["actions_used_pcc"]["ok"] and not v["psm1_pos_mm_max"]["ok"]
    v = gates.e2e_verdict({"actions_used_pcc": 0.9995, "psm1_pos_mm_max": 0.5}, "gate", g)
    assert v["actions_used_pcc"]["ok"] and v["psm1_pos_mm_max"]["ok"]
