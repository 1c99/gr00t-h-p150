"""TtPolicy's trace bookkeeping and prompt padding with a fake ttnn: a failed capture leaves no trace behind, a new
prompt layout releases the live traces before it allocates, and an untiled prompt is padded with masked tokens."""

from __future__ import annotations

import importlib
import sys
import types
from unittest import mock

import pytest
import torch

from tt_gr00t_h.arch import GR00T_H
from tt_gr00t_h.host.processor import ModelInputs

FAKED = ("models", "models.tt_dit", "models.tt_dit.encoders", "models.tt_dit.encoders.qwen3vl",
         "models.tt_dit.encoders.qwen3vl.model_qwen3vl", "models.tt_dit.encoders.qwen3vl.vision_qwen3vl",
         "models.tt_dit.utils", "models.tt_dit.utils.tensor")
LOADED = ("tt_gr00t_h.tt.pipeline", "tt_gr00t_h.tt.backbone", "tt_gr00t_h.tt.action_head")


class FakeTtnn(types.ModuleType):
    def __init__(self, log):
        super().__init__("ttnn")
        self.log, self.ids = log, 0

    def begin_trace_capture(self, mesh, cq_id):
        self.ids += 1
        self.log.append(("begin", self.ids))
        return self.ids

    def end_trace_capture(self, mesh, tid, cq_id):
        self.log.append(("end", tid))

    def release_trace(self, mesh, tid):
        self.log.append(("release", tid))

    def deallocate(self, t):
        self.log.append(("free", t))

    def execute_trace(self, mesh, tid, cq_id, blocking):
        self.log.append(("replay", tid))

    def copy_host_to_device_tensor(self, host, dev, cq_id):
        pass

    def to_torch(self, x):
        return torch.zeros(1, 64, 160)

    def __getattr__(self, name):
        return mock.MagicMock(name=name)


class Buffers:
    def __init__(self, log):
        self.log, self.n = log, 0

    def new(self, kind):
        self.n += 1
        return f"{kind}{self.n}"


class FakeBackbone:
    def __init__(self, log, buf):
        self.log, self.buf, self.fail = log, buf, False

    def layout(self, ids, grid):
        self.log.append(("layout", tuple(ids.shape)))
        return mock.MagicMock()

    def upload_inputs(self, ids, px):
        return self.buf.new("patches"), self.buf.new("ids")

    def host_inputs(self, ids, px):
        return "host_patches", "host_ids"

    def forward(self, patches, ids, lay):
        if self.fail:
            raise RuntimeError("capture failed")
        return self.buf.new("hs")


class FakeHead:
    def __init__(self, buf):
        self.buf = buf

    def masks(self, image_mask, attention_mask):
        return {"text_mask": self.buf.new("text_mask"), "image_mask": self.buf.new("image_mask")}

    def token_table(self, state):
        return None

    def upload_noise(self, noise, host_only=False):
        return "host_noise" if host_only else self.buf.new("noise")

    def upload_table(self, table, host_only=False):
        return "host_table" if host_only else self.buf.new("table")

    def prepare(self, hs, masks, table):
        return {}

    def sample(self, noise, ctx, stages=None):
        return self.buf.new("actions")

    def release(self, ctx):
        pass


@pytest.fixture
def pipeline(monkeypatch):
    log = []
    monkeypatch.setitem(sys.modules, "ttnn", FakeTtnn(log))
    for name in FAKED:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock(name=name))
    for name in LOADED:
        monkeypatch.delitem(sys.modules, name, raising=False)
    mod = importlib.import_module("tt_gr00t_h.tt.pipeline")
    yield mod, log
    for name in LOADED:
        sys.modules.pop(name, None)


def inputs(seq: int, image_rows: int = 8) -> ModelInputs:
    ids = torch.full((1, seq), 7)
    ids[0, 4:4 + image_rows] = GR00T_H.text.image_token_id
    return ModelInputs(input_ids=ids, attention_mask=torch.ones(1, seq, dtype=torch.long),
                       pixel_values=torch.zeros(4, 1536), image_grid_thw=torch.tensor([[1, 4, 8]]),
                       state=torch.zeros(1, 1, 132), embodiment_id=5)


def policy(mod, log, traced=True):
    buf = Buffers(log)
    bb = FakeBackbone(log, buf)
    return mod.TtPolicy("mesh", bb, FakeHead(buf), traced=traced), bb


NOISE = torch.zeros(1, 50, 132)


def test_failed_capture_leaves_no_trace_and_frees_its_inputs(pipeline):
    mod, log = pipeline
    p, bb = policy(mod, log)
    x = inputs(96)
    p(x, NOISE)
    bb.fail = True
    log.clear()
    with pytest.raises(RuntimeError, match="capture failed"):
        p(x, NOISE)
    lay = p._layout(x)
    assert lay.trace is None
    assert ("end", 1) in log and ("release", 1) in log
    freed = {t for e, t in log if e == "free"}
    assert {"patches", "ids", "noise", "table"} <= {t.rstrip("0123456789") for t in freed}
    assert log.index(("end", 1)) < log.index(("release", 1))
    bb.fail = False
    p(x, NOISE)
    assert p._layout(x).trace is not None and p._layout(x).trace.trace_id == 2


def test_new_layout_releases_live_traces_before_allocating(pipeline):
    mod, log = pipeline
    p, _ = policy(mod, log)
    a, b = inputs(96), inputs(128)
    p(a, NOISE)
    p(a, NOISE)
    assert p._layout(a).trace.trace_id == 1
    p(b, NOISE)
    assert log.index(("release", 1)) < log.index(("layout", (1, 128)))
    assert p._layout(a).trace is None
    p(b, NOISE)
    assert p._layout(b).trace.trace_id == 2
    p(a, NOISE)
    assert ("release", 2) in log and p._layout(b).trace is None and p._layout(a).trace.trace_id == 3
    assert log[-1] == ("replay", 3)


def test_close_releases_every_trace(pipeline):
    mod, log = pipeline
    p, _ = policy(mod, log)
    p(inputs(96), NOISE)
    p(inputs(96), NOISE)
    p.close()
    assert ("release", 1) in log and not p._layouts


def test_untiled_prompt_is_right_padded_with_masked_tokens(pipeline):
    mod, log = pipeline
    x = inputs(95)
    y = mod.pad_to_tile(x)
    assert y.input_ids.shape == (1, 96) and y.attention_mask.shape == (1, 96)
    assert torch.equal(y.input_ids[:, :95], x.input_ids) and torch.equal(y.attention_mask[:, :95], x.attention_mask)
    assert int(y.attention_mask[0, 95]) == 0 and int(y.input_ids[0, 95]) != GR00T_H.text.image_token_id
    assert mod.pad_to_tile(inputs(96)) is not None and mod.pad_to_tile(inputs(96)).input_ids.shape == (1, 96)


def test_prompts_padded_to_one_length_get_their_own_layouts(pipeline):
    mod, log = pipeline
    p, _ = policy(mod, log, traced=False)
    p(inputs(95), NOISE)
    p(inputs(94), NOISE)
    assert [e for e in log if e[0] == "layout"] == [("layout", (1, 96)), ("layout", (1, 96))]
    assert len(p._layouts) == 2
