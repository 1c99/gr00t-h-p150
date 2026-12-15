"""TtBackbone's compute configs with a fake ttnn and tt_dit: accurate puts the vision patch embedding at HiFi4 with
fp32 accumulation on top of tt_dit's high-fidelity linears; fast leaves tt_dit's defaults alone."""

from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import pytest

from tt_gr00t_h.tt.profiles import PROFILES

FAKED = ("models", "models.tt_dit", "models.tt_dit.encoders", "models.tt_dit.encoders.qwen3vl",
         "models.tt_dit.encoders.qwen3vl.model_qwen3vl", "models.tt_dit.utils", "models.tt_dit.utils.tensor")
VISION_MOD = "models.tt_dit.encoders.qwen3vl.vision_qwen3vl"
TT_DIT_DEFAULT = "tt_dit default"


class FakePart:
    def __init__(self, **kw):
        self.kw = kw
        self.patch_embed = types.SimpleNamespace(proj=types.SimpleNamespace(compute_config=TT_DIT_DEFAULT))

    def load_torch_state_dict(self, sd):
        pass


@pytest.fixture
def backbone(monkeypatch):
    ttnn = types.ModuleType("ttnn")
    ttnn.MathFidelity = types.SimpleNamespace(HiFi2="HiFi2", HiFi4="HiFi4")
    ttnn.WormholeComputeKernelConfig = lambda **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    for name in FAKED:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    monkeypatch.setitem(sys.modules, VISION_MOD, types.SimpleNamespace(Qwen3VlVisionModel=FakePart,
                                                                       vision_cu_seqlens=None))
    sys.modules["models.tt_dit.encoders.qwen3vl.model_qwen3vl"].Qwen3VlTextEncoder = FakePart
    monkeypatch.delitem(sys.modules, "tt_gr00t_h.tt.backbone", raising=False)
    yield importlib.import_module("tt_gr00t_h.tt.backbone")
    sys.modules.pop("tt_gr00t_h.tt.backbone", None)


def build(mod, profile):
    return mod.TtBackbone("mesh", mock.MagicMock(), PROFILES[profile])


def test_accurate_patch_embed_runs_at_hifi4_with_fp32_accumulation(backbone):
    bb = build(backbone, "accurate")
    cfg = bb.vision.patch_embed.proj.compute_config
    assert (cfg.math_fidelity, cfg.fp32_dest_acc_en) == ("HiFi4", True)
    assert bb.vision.kw["high_fidelity_linears"] and bb.text.kw["high_fidelity_linears"]


def test_fast_keeps_tt_dit_default_backbone_configs(backbone):
    bb = build(backbone, "fast")
    assert bb.vision.patch_embed.proj.compute_config == TT_DIT_DEFAULT
    assert not bb.vision.kw["high_fidelity_linears"] and not bb.text.kw["high_fidelity_linears"]
