import json

import numpy as np
import pytest
import torch

from tt_gr00t_h import PACKAGE_REPO, __version__
from tt_gr00t_h.api import BACKENDS, DEFAULT_EMBODIMENT, Gr00tH
from tt_gr00t_h.tests.conftest import SAMPLE, needs_real


def test_package_identity():
    assert PACKAGE_REPO == "1c99/gr00t-h-p150" and __version__
    import tt_gr00t_h

    assert tt_gr00t_h.Gr00tH is Gr00tH


def test_noise_is_seeded_standard_normal():
    a, sa = Gr00tH.noise(7)
    b, sb = Gr00tH.noise(7)
    c, _ = Gr00tH.noise(8)
    assert sa == sb == 7 and a.shape == (1, 50, 132) and a.dtype == torch.float32
    assert torch.equal(a, b) and not torch.equal(a, c)
    big, _ = Gr00tH.noise(0)
    assert abs(float(big.mean())) < 0.05 and abs(float(big.std()) - 1) < 0.05


def test_noise_without_seed_reports_the_seed_it_drew():
    n, seed = Gr00tH.noise(None)
    assert isinstance(seed, int) and torch.equal(n, Gr00tH.noise(seed)[0])


def test_unknown_backend_raises_before_loading():
    with pytest.raises(ValueError, match="backend"):
        Gr00tH("cuda", "accurate", DEFAULT_EMBODIMENT, "/nonexistent", "/nonexistent")
    assert BACKENDS == ("tt", "cpu_fp32")


def test_from_pretrained_reads_env(monkeypatch, tmp_path):
    seen = {}

    def init(self, backend, profile, embodiment, weights_dir, qwen_dir, device=None, traced=False, perturb=0.0):
        seen.update(backend=backend, profile=profile, embodiment=embodiment, w=weights_dir, q=qwen_dir, device=device,
                    traced=traced)

    monkeypatch.setattr(Gr00tH, "__init__", init)
    monkeypatch.setenv("GR00T_H_BACKEND", "cpu_fp32")
    monkeypatch.setenv("GR00T_H_PROFILE", "fast")
    monkeypatch.setenv("GR00T_H_WEIGHTS_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("GR00T_H_QWEN_DIR", str(tmp_path / "q"))
    monkeypatch.delenv("GR00T_H_EMBODIMENT", raising=False)
    monkeypatch.delenv("GR00T_H_TRACE", raising=False)
    Gr00tH.from_pretrained()
    assert seen == {"backend": "cpu_fp32", "profile": "fast", "embodiment": "ucb_dvrk", "w": tmp_path / "w",
                    "q": tmp_path / "q", "device": None, "traced": False}
    Gr00tH.from_pretrained(backend="tt", profile="accurate", device="dev")
    assert (seen["backend"], seen["profile"], seen["device"]) == ("tt", "accurate", "dev")


@pytest.fixture
def fake_tt(monkeypatch):
    """The tt backend's modules replaced by fakes; returns the device open/close events."""
    import contextlib
    import sys
    import types

    from tt_gr00t_h import api
    from tt_gr00t_h.reference import action_head

    events = []

    @contextlib.contextmanager
    def open_p150(trace_region_size=0):
        events.append(("open", trace_region_size))
        yield "own-mesh"
        events.append(("close",))

    class Policy:
        def __init__(self, mesh, backbone, head, traced=False):
            self.mesh, self.traced = mesh, traced

        def close(self):
            events.append(("policy.close", self.mesh))

    mods = {"tt_gr00t_h.tt.device": {"open_p150": open_p150},
            "tt_gr00t_h.tt.pipeline": {"TtPolicy": Policy, "TRACE_REGION_SIZE": 123},
            "tt_gr00t_h.tt.backbone": {"TtBackbone": lambda *a: None},
            "tt_gr00t_h.tt.action_head": {"TtActionHead": lambda *a: None},
            "tt_gr00t_h.tt.profiles": {"PROFILES": {"accurate": None}}}
    for name, attrs in mods.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))
    monkeypatch.setattr(api, "Processor", lambda *a: types.SimpleNamespace(emb=types.SimpleNamespace(projector=5)))
    monkeypatch.setattr(api, "Checkpoint", lambda *a, **k: types.SimpleNamespace(prefixed=lambda p: {}))
    monkeypatch.setattr(action_head, "HeadWeights", lambda *a, **k: None)
    return events


def test_tt_backend_without_a_device_opens_and_closes_its_own(fake_tt):
    p = Gr00tH("tt", "accurate", DEFAULT_EMBODIMENT, "w", "q", traced=True)
    assert p.device == "own-mesh" and fake_tt == [("open", 123)]
    p.close()
    assert fake_tt == [("open", 123), ("policy.close", "own-mesh"), ("close",)]
    Gr00tH("tt", "accurate", DEFAULT_EMBODIMENT, "w", "q").close()
    assert fake_tt[-3:] == [("open", 0), ("policy.close", "own-mesh"), ("close",)]


def test_tt_backend_leaves_a_given_device_open(fake_tt):
    p = Gr00tH("tt", "accurate", DEFAULT_EMBODIMENT, "w", "q", device="their-mesh")
    p.close()
    assert fake_tt == [("policy.close", "their-mesh")]


@needs_real
def test_cpu_fp32_reproduces_the_sample_reference():
    """The cpu_fp32 backend on the shipped sample, same seed, against its stored reference."""
    from PIL import Image

    s = json.loads(SAMPLE.read_text())
    ref = json.loads(SAMPLE.with_suffix(".reference.json").read_text())
    policy = Gr00tH.from_pretrained(backend="cpu_fp32")
    frame = np.asarray(Image.open(SAMPLE.parent / s["images"]["camera_left"]).convert("RGB"))
    state = {k: np.asarray(v, np.float32) for k, v in s["state"].items()}
    chunk = policy({"camera_left": frame}, state, s["instruction"], seed=s["seed"])
    assert chunk.seed == ref["seed"]
    for k, v in ref["actions"].items():
        np.testing.assert_allclose(chunk.actions[k], v, rtol=0, atol=1e-4)
