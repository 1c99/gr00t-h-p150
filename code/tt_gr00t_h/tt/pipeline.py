"""The whole policy on the p150: backbone, VL LayerNorm and cross K/V, 4 Euler steps. Eager, or one metal trace per
prompt layout (`traced=True`).

Per observation the host uploads four things: the image patches, the token ids, the noise and the token table (action
bias + position embedding + the state token). Everything else a prompt layout fixes (rope and position tables, the
vision row gather, the cross-attention key masks) is uploaded once per layout and cached. The traced graph reads the
four inputs from persistent device buffers (copy_host_to_device_tensor before each replay) and writes the fp32
action chunk to a persistent output buffer. Trace needs fast dispatch and a trace region on the device
(open_p150(trace_region_size=...)); a layout's first call runs eagerly to compile the programs, then captures.

At most one trace is live. A replay writes to the addresses its capture freed, so a buffer allocated after the capture
can be overwritten; every allocation of persistent buffers (a new layout's constants, a capture's input buffers)
releases the live traces first. A layout whose trace was released captures again on its next call.

The device path takes a tile-aligned prompt: pad_to_tile right-pads the token ids with masked tokens. The text
decoder is causal, so no real token attends to a pad row, and the action head's key masks drop the pad rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

import ttnn

from tt_gr00t_h.host.processor import ModelInputs
from tt_gr00t_h.tt.action_head import TtActionHead
from tt_gr00t_h.tt.backbone import TILE, Layout, TtBackbone

TRACE_REGION_SIZE = 200 << 20
CQ = 0
PAD_ID = 0  # any id: the attention mask drops the row


def pad_to_tile(inputs: ModelInputs) -> ModelInputs:
    pad = -inputs.input_ids.shape[1] % TILE
    if not pad:
        return inputs
    return replace(inputs, input_ids=F.pad(inputs.input_ids, (0, pad), value=PAD_ID),
                   attention_mask=F.pad(inputs.attention_mask, (0, pad), value=0))


@dataclass
class _Trace:
    inputs: tuple  # patches, ids, noise, table device buffers
    output: object = None
    trace_id: object = None


@dataclass
class _LayoutState:
    backbone: Layout
    masks: dict
    trace: _Trace | None = None
    calls: int = 0


class TtPolicy:
    def __init__(self, mesh, backbone: TtBackbone, head: TtActionHead, traced: bool = False):
        self.mesh, self.backbone, self.head, self.traced = mesh, backbone, head, traced
        self._layouts: dict[tuple, _LayoutState] = {}

    def _layout(self, inputs: ModelInputs) -> _LayoutState:
        key = (TtBackbone.layout_key(inputs.input_ids, inputs.image_grid_thw), tuple(inputs.attention_mask[0].tolist()))
        st = self._layouts.get(key)
        if st is None:
            self._release_traces()
            st = _LayoutState(self.backbone.layout(inputs.input_ids, inputs.image_grid_thw),
                              self.head.masks(inputs.image_mask, inputs.attention_mask))
            self._layouts[key] = st
        return st

    def graph(self, patches, ids, noise, table, lay: _LayoutState, stages: dict | None = None):
        """Device ops only: the four input buffers -> new device fp32 (1, 64, 160) actions."""
        hs = self.backbone.forward(patches, ids, lay.backbone)
        ctx = self.head.prepare(hs, lay.masks, table)
        ttnn.deallocate(hs)
        x = self.head.sample(noise, ctx, stages)
        self.head.release(ctx)
        return x

    def eager(self, inputs: ModelInputs, noise: torch.Tensor, stages: dict | None = None) -> torch.Tensor:
        inputs = pad_to_tile(inputs)
        lay = self._layout(inputs)
        patches, ids = self.backbone.upload_inputs(inputs.input_ids, inputs.pixel_values)
        x0 = self.head.upload_noise(noise)
        table = self.head.upload_table(self.head.token_table(inputs.state))
        x = self.graph(patches, ids, x0, table, lay, stages)
        out = TtActionHead.read_actions(x)
        for t in (x, x0, table, patches, ids):
            ttnn.deallocate(t)
        return out

    def __call__(self, inputs: ModelInputs, noise: torch.Tensor) -> torch.Tensor:
        """(1, 50, 132) fp32 normalised actions."""
        if not self.traced:
            return self.eager(inputs, noise)
        inputs = pad_to_tile(inputs)
        lay = self._layout(inputs)
        lay.calls += 1
        if lay.trace is None:
            if lay.calls == 1:
                return self.eager(inputs, noise)  # compiles every program before the capture
            self._capture(inputs, noise, lay)
        return self._replay(inputs, noise, lay)

    def _host_inputs(self, inputs: ModelInputs, noise: torch.Tensor) -> tuple:
        patches, ids = self.backbone.host_inputs(inputs.input_ids, inputs.pixel_values)
        return (patches, ids, self.head.upload_noise(noise, host_only=True),
                self.head.upload_table(self.head.token_table(inputs.state), host_only=True))

    def _capture(self, inputs: ModelInputs, noise: torch.Tensor, lay: _LayoutState):
        self._release_traces()
        patches, ids = self.backbone.upload_inputs(inputs.input_ids, inputs.pixel_values)
        bufs = (patches, ids, self.head.upload_noise(noise), self.head.upload_table(self.head.token_table(inputs.state)))
        tid = None
        try:
            tid = ttnn.begin_trace_capture(self.mesh, cq_id=CQ)
            try:
                out = self.graph(*bufs, lay)
            finally:
                ttnn.end_trace_capture(self.mesh, tid, cq_id=CQ)
        except BaseException:
            if tid is not None:
                ttnn.release_trace(self.mesh, tid)
            for t in bufs:
                ttnn.deallocate(t)
            raise
        lay.trace = _Trace(inputs=bufs, output=out, trace_id=tid)

    def _replay(self, inputs: ModelInputs, noise: torch.Tensor, lay: _LayoutState) -> torch.Tensor:
        tr = lay.trace
        for host, dev in zip(self._host_inputs(inputs, noise), tr.inputs):
            ttnn.copy_host_to_device_tensor(host, dev, cq_id=CQ)
        ttnn.execute_trace(self.mesh, tr.trace_id, cq_id=CQ, blocking=False)
        return TtActionHead.read_actions(tr.output)

    def _release_traces(self):
        for st in self._layouts.values():
            if st.trace is not None:
                ttnn.release_trace(self.mesh, st.trace.trace_id)
                for t in (*st.trace.inputs, st.trace.output):
                    ttnn.deallocate(t)
                st.trace = None

    def close(self):
        self._release_traces()
        for st in self._layouts.values():
            st.backbone.release()
            for k in ("text_mask", "image_mask"):
                ttnn.deallocate(st.masks[k])
        self._layouts.clear()
