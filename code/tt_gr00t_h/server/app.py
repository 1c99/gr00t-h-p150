"""FastAPI server: POST /predict with one observation (camera frames, robot state, instruction) -> a 50-step action
chunk of absolute actions.

Env: GR00T_H_BACKEND (tt | cpu_fp32, default tt), GR00T_H_PROFILE (accurate | fast), GR00T_H_EMBODIMENT (ucb_dvrk),
GR00T_H_WEIGHTS_DIR, GR00T_H_QWEN_DIR (else the Hub at the pinned revisions), GR00T_H_TRACE (1: one metal trace per
prompt layout, captured on its second request),
TT_MESH_SHAPE (1x1 only).
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import io
import math
import os
import re
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from tt_gr00t_h import PACKAGE_REPO, __version__
from tt_gr00t_h.arch import GR00T_H_REVISION

MODEL = PACKAGE_REPO.split("/")[-1]
MAX_BYTES = 8 << 20
MAX_SIDE = 4096
STATE: dict = {}
LOCK = threading.Lock()


def parse_mesh_shape(text: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) != 2:
        raise ValueError(f"mesh shape {text!r}: expected two integers")
    if tuple(nums) != (1, 1):
        raise ValueError(f"mesh shape {text!r}: this package runs on one p150 (1x1)")
    return nums[0], nums[1]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: dict[str, str]
    state: dict[str, list[float]]
    instruction: str
    seed: int | None = None


def decode_image(name: str, b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"images.{name} is not valid base64: {e}") from e
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"images.{name} is over {MAX_BYTES} bytes")
    try:
        im = Image.open(io.BytesIO(raw))
        if im.format not in ("PNG", "JPEG"):
            raise HTTPException(400, f"images.{name} format {im.format}: expected PNG or JPEG")
        if max(im.size) > MAX_SIDE:
            raise HTTPException(413, f"images.{name} is {im.size[0]} x {im.size[1]}; the limit is {MAX_SIDE} a side")
        if im.mode not in ("RGB", "RGBA", "L", "P"):
            raise HTTPException(400, f"images.{name} mode {im.mode}: expected an 8-bit RGB image")
        im = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"images.{name} cannot be decoded: {e}") from e
    return np.asarray(im, dtype=np.uint8)


def state_widths(policy) -> dict[str, int]:
    """Width of every state key the embodiment needs, from its normalisation statistics."""
    emb = policy.processor.emb
    return {k: len(emb.stats["state"][k]["mean"]) for k in emb.state_inputs()}


def check_request(policy, req: PredictRequest) -> tuple[dict, dict]:
    emb = policy.processor.emb
    missing = [c for c in emb.cameras if c not in req.images]
    extra = [c for c in req.images if c not in emb.cameras]
    if missing or extra:
        raise HTTPException(422, f"images: {emb.tag} takes cameras {list(emb.cameras)}; missing {missing}, "
                                 f"unknown {extra}")
    widths = state_widths(policy)
    missing = [k for k in widths if k not in req.state]
    extra = [k for k in req.state if k not in widths]
    if missing or extra:
        raise HTTPException(422, f"state: {emb.tag} takes keys {list(widths)}; missing {missing}, unknown {extra}")
    bad = {k: len(v) for k, v in req.state.items() if len(v) != widths[k]}
    if bad:
        raise HTTPException(422, f"state widths {bad}: expected {({k: widths[k] for k in bad})}")
    if not all(math.isfinite(x) for v in req.state.values() for x in v):
        raise HTTPException(422, "state holds a non-finite value")
    if not req.instruction.strip():
        raise HTTPException(422, "instruction is empty")
    frames = {c: decode_image(c, req.images[c]) for c in emb.cameras}
    state = {k: np.asarray(v, np.float32) for k, v in req.state.items()}
    return frames, state


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        from tt_gr00t_h.api import Gr00tH

        backend = os.environ.get("GR00T_H_BACKEND", "tt")
        parse_mesh_shape(os.environ.get("TT_MESH_SHAPE", "1x1"))
        with contextlib.ExitStack() as stack:
            device = None
            traced = os.environ.get("GR00T_H_TRACE", "0") == "1"
            if backend == "tt":
                from tt_gr00t_h.tt.device import open_p150
                from tt_gr00t_h.tt.pipeline import TRACE_REGION_SIZE

                device = stack.enter_context(open_p150(trace_region_size=TRACE_REGION_SIZE if traced else 0))
            policy = Gr00tH.from_pretrained(backend=backend, device=device, traced=traced and backend == "tt")
            stack.callback(policy.close)
            STATE["model"] = policy
            yield
            STATE.clear()
            return
    yield


app = FastAPI(title=MODEL, version=__version__, lifespan=lifespan)


def model():
    m = STATE.get("model")
    if m is None:
        raise HTTPException(503, "starting")
    return m


@app.get("/health")
def health():
    model()
    return {"status": "ok"}


@app.get("/info")
def info():
    m = model()
    emb = m.processor.emb
    return {"model": MODEL, "version": __version__, "backend": m.backend, "profile": m.profile,
            "embodiment": emb.tag, "cameras": list(emb.cameras), "state": state_widths(m),
            "actions": [g.key for g in emb.actions], "action_horizon": emb.horizon, "revision": GR00T_H_REVISION}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    m = model()
    frames, state = check_request(m, req)
    t1 = time.perf_counter()
    with LOCK:
        t2 = time.perf_counter()
        try:
            chunk = m(frames, state, req.instruction, seed=req.seed)
        except NotImplementedError as e:
            raise HTTPException(422, f"this input is outside what the port runs: {e}") from e
        except FloatingPointError as e:
            raise HTTPException(500, str(e)) from e
    t3 = time.perf_counter()
    timing = {"request": 1e3 * (t1 - t0), "lock_wait": 1e3 * (t2 - t1), "model_call": 1e3 * (t3 - t2)}
    timing.update({f"model_call.{k}": v for k, v in chunk.timing_ms.items()})
    timing["total"] = 1e3 * (time.perf_counter() - t0)
    return {"model": MODEL, "backend": m.backend, "profile": m.profile, "embodiment": m.processor.emb.tag,
            "seed": chunk.seed, "action_horizon": m.processor.emb.horizon,
            "actions": {k: np.asarray(v, np.float32).tolist() for k, v in chunk.actions.items()},
            "timing_ms": {k: round(v, 2) for k, v in timing.items()}}
