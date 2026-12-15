"""End to end on the p150 through the production path (`Gr00tH.__call__`: camera frame, raw state, instruction,
with the golden noise), against the upstream fp32 CPU goldens, with the gates of test_e2e_device.gates.json.

  gate / heldout      every golden observation of the split; the split's worst value must meet every gate
  negative controls   another observation's noise, another observation's image: each must miss every gate;
                      weight noise (accurate): each must miss every gate of both splits
  traced              the traced policy returns the eager policy's action chunk bit for bit, also when it switches
                      between prompt layouts
  unaligned prompt    instructions whose prompt is not a multiple of 32 tokens, against the fp32 CPU reference on the
                      same inputs and noise, with the gate-split gates
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tt_gr00t_h.tests.device_common import goldens_dir, write_result

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

from tt_gr00t_h import gates  # noqa: E402
from tt_gr00t_h.api import Gr00tH  # noqa: E402
from tt_gr00t_h.e2e import golden_observation, negative_controls, run_split, score  # noqa: E402
from tt_gr00t_h.tt.device import open_p150, resolve_dispatch  # noqa: E402
from tt_gr00t_h.tt.pipeline import TRACE_REGION_SIZE, TILE  # noqa: E402

PERTURB = 0.05
UNALIGNED = ("pick up the needle", "perform the suturing task carefully on the tissue")


@pytest.fixture(scope="module", params=["accurate", "fast"])
def policy(request):
    goldens_dir()
    with open_p150(trace_region_size=TRACE_REGION_SIZE) as mesh:
        g = mesh.compute_with_storage_grid_size()
        write_result(f"device.{request.param}", {"compute_grid": [g.x, g.y], "dispatch": resolve_dispatch()})
        p = Gr00tH.from_pretrained(backend="tt", profile=request.param, device=mesh, traced=False)
        yield p
        p.close()


@pytest.fixture(scope="module")
def fp32_unaligned():
    """The fp32 CPU reference on the first gate observation's frame, state and noise with each UNALIGNED instruction."""
    obs = golden_observation(sorted(goldens_dir().glob("gate_*.pt"))[0])
    ref = Gr00tH.from_pretrained(backend="cpu_fp32")
    out = []
    for text in UNALIGNED:
        seq = ref.processor(obs["frames"], obs["state"], text).input_ids.shape[1]
        assert seq % TILE, f"{text!r} gives {seq} tokens, a tile multiple: not an unaligned prompt"
        c = ref(obs["frames"], obs["state"], text, noise=obs["noise"])
        out.append({**obs, "name": f"{obs['name']}:{text}", "instruction": text, "tokens": seq,
                    "normalized": torch.from_numpy(c.normalized)[None], "decoded": c.actions})
    return out


@pytest.mark.parametrize("split", ["gate", "heldout"])
def test_split_meets_frozen_gates(policy, split):
    res = run_split(policy, goldens_dir(), split)
    verdict = gates.e2e_verdict(res["worst"], split)
    write_result(f"e2e.{split}.{policy.profile}", {**res, "verdict": verdict})
    assert verdict, f"no frozen gates for split {split}"
    bad = {k: v for k, v in verdict.items() if not v["ok"]}
    assert not bad, f"{policy.profile} {split}: {bad}"


def test_negative_controls_miss_a_gate(policy):
    res = negative_controls(policy, goldens_dir())
    write_result(f"e2e.negative.{policy.profile}", res)
    for name, metrics in res.items():
        verdict = gates.e2e_verdict(metrics, "gate")
        passed = [k for k, v in verdict.items() if v["ok"]]
        assert verdict and not passed, f"{name} passes gates {passed}"


def test_weight_noise_control_misses_every_gate(policy):
    if policy.profile != "accurate":
        pytest.skip("one weight-noise control, in the accurate profile")
    noisy = Gr00tH.from_pretrained(backend="tt", profile="accurate", device=policy.device, perturb=PERTURB)
    try:
        res = {s: run_split(noisy, goldens_dir(), s) for s in ("gate", "heldout")}
    finally:
        noisy.close()
    verdict = {s: gates.e2e_verdict(r["worst"], s) for s, r in res.items()}
    write_result("e2e.weight_noise.accurate", {"perturb": PERTURB, **res, "verdict": verdict})
    for s, v in verdict.items():
        passed = [k for k, x in v.items() if x["ok"]]
        assert v and not passed, f"weight noise {PERTURB} passes {s} gates {passed}"


def test_unaligned_prompt_meets_gate_split_gates(policy, fp32_unaligned):
    per = {o["name"]: {"tokens": o["tokens"], **score(policy, o)} for o in fp32_unaligned}
    verdict = {n: gates.e2e_verdict(m, "gate") for n, m in per.items()}
    write_result(f"e2e.unaligned.{policy.profile}", {"observations": per, "verdict": verdict})
    bad = {n: {k: x for k, x in v.items() if not x["ok"]} for n, v in verdict.items()}
    assert not any(bad.values()), f"{policy.profile}: {bad}"


def test_traced_equals_eager_across_layout_switches(policy):
    base = golden_observation(sorted(goldens_dir().glob("gate_*.pt"))[0])
    obs = {"a": base, **{k: {**base, "instruction": t} for k, t in zip("bc", UNALIGNED)}}
    run = lambda o: policy(o["frames"], o["state"], o["instruction"], noise=o["noise"]).normalized  # noqa: E731
    eager = {k: run(o) for k, o in obs.items()}
    order = "aabbaaccaba"
    policy._tt.traced = True
    try:
        traced = [(k, run(obs[k])) for k in order]
    finally:
        policy._tt.traced = False
    same = [bool(np.array_equal(eager[k], t)) for k, t in traced]
    write_result(f"e2e.layout_switch.{policy.profile}", {"order": order, "bitwise": same})
    assert all(same), f"{policy.profile}: traced differs from eager at calls {[i for i, s in enumerate(same) if not s]}"


def test_traced_equals_eager(policy):
    obs = [golden_observation(p) for p in sorted(goldens_dir().glob("*.pt"))[:2]]
    eager = [policy(o["frames"], o["state"], o["instruction"], noise=o["noise"]).normalized for o in obs]
    policy._tt.traced = True
    try:
        for _ in range(2):  # compile, then capture
            policy(obs[0]["frames"], obs[0]["state"], obs[0]["instruction"], noise=obs[0]["noise"])
        traced = [policy(o["frames"], o["state"], o["instruction"], noise=o["noise"]).normalized for o in obs]
    finally:
        policy._tt.traced = False
    for o, e, t in zip(obs, eager, traced):
        assert np.array_equal(e, t), f"{o['name']}: traced differs from eager by {np.abs(e - t).max()}"
