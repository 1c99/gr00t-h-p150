"""FastAPI server: POST /predict with one observation (camera frames, robot state, instruction) -> a 50-step action
chunk of absolute actions. GET /info, /demo and /health follow TT-Robotics' policy-server contract
(github.com/jashansinghTT/tacit docs/POLICY-SERVER.md): /info carries the `inputs` block, /demo the shipped sample and
its fp32 CPU reference chunk.

A camera frame is a base64 PNG or JPEG string, or `{"rgb8": <base64 of the H x W x 3 uint8 pixels, row-major>,
"height": H, "width": W}`: the raw pixels skip the image decode, which is most of the request time for a 1.4 MB PNG.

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
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from tt_gr00t_h import PACKAGE_REPO, __version__
from tt_gr00t_h.arch import GR00T_H_REVISION

MODEL = PACKAGE_REPO.split("/")[-1]
SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "ucb_565_00060.json"
REFERENCE = SAMPLE.with_suffix(".reference.json")
IMAGE_ENCODINGS = ["base64 PNG", "base64 JPEG", "{rgb8: base64 H*W*3 uint8 row-major, height, width}"]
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


class RawImage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rgb8: str
    height: int = Field(ge=1)
    width: int = Field(ge=1)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    images: dict[str, str | RawImage]
    state: dict[str, list[float]]
    instruction: str
    seed: int | None = None


def _b64(name: str, b64: str, limit: int) -> bytes:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(400, f"images.{name} is not valid base64: {e}") from e
    if len(raw) > limit:
        raise HTTPException(413, f"images.{name} is over {limit} bytes")
    return raw


def decode_raw(name: str, img: RawImage) -> np.ndarray:
    if max(img.height, img.width) > MAX_SIDE:
        raise HTTPException(413, f"images.{name} is {img.width} x {img.height}; the limit is {MAX_SIDE} a side")
    raw = _b64(name, img.rgb8, 3 * MAX_SIDE * MAX_SIDE)
    if len(raw) != img.height * img.width * 3:
        raise HTTPException(400, f"images.{name}.rgb8 holds {len(raw)} bytes; {img.height} x {img.width} x 3 needs "
                                 f"{img.height * img.width * 3}")
    return np.frombuffer(raw, np.uint8).reshape(img.height, img.width, 3)


def decode_image(name: str, value: str | RawImage) -> np.ndarray:
    if isinstance(value, RawImage):
        return decode_raw(name, value)
    raw = _b64(name, value, MAX_BYTES)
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
    m = model()
    return {"status": "ok", "model": MODEL, "device": "blackhole:0" if m.backend == "tt" else "cpu"}


@app.get("/info")
def info():
    m = model()
    emb = m.processor.emb
    return {"model": MODEL, "name": MODEL, "status": "ok", "version": __version__, "backend": m.backend,
            "profile": m.profile, "embodiment": emb.tag, "cameras": list(emb.cameras), "state": state_widths(m),
            "actions": [g.key for g in emb.actions], "action_horizon": emb.horizon, "revision": GR00T_H_REVISION,
            "inputs": {"embodiment": emb.tag, "cameras": list(emb.cameras), "frames_per_camera": 1,
                       "image_side_bounds": [1, MAX_SIDE], "image_encodings": IMAGE_ENCODINGS,
                       "state_groups": state_widths(m), "state_steps": 1, "action_groups": emb.action_widths(),
                       "action_horizon": emb.horizon},
            "outputs": {"actions": "absolute actions per group, action_horizon rows, in the units of the state group "
                                   "of the same name (a pose is xyz + quaternion xyzw)",
                        "timing_ms": ["request", "lock_wait", "model_call", "device", "total"]},
            "notes": ["Research use only. The actions are not for controlling a robot on a patient.",
                      "seed (optional) fixes the diffusion noise; /demo uses seed 0."]}


@app.get("/demo")
def demo():
    model()
    from tt_gr00t_h.server.client import build_sample_request

    ref = json.loads(REFERENCE.read_text())
    return {"request": build_sample_request(SAMPLE, seed=ref["seed"]),
            "expected": {"actions": ref["actions"], "reference": f"{ref['backend']} (samples/{REFERENCE.name})"}}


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
    if m.backend == "tt" and "model" in chunk.timing_ms:  # the contract's `device`: inputs up, the p150 run, readback
        timing["device"] = chunk.timing_ms["model"]
    timing["total"] = 1e3 * (time.perf_counter() - t0)
    return {"model": MODEL, "backend": m.backend, "profile": m.profile, "embodiment": m.processor.emb.tag,
            "seed": chunk.seed, "action_horizon": m.processor.emb.horizon,
            "actions": {k: np.asarray(v, np.float32).tolist() for k, v in chunk.actions.items()},
            "timing_ms": {k: round(v, 2) for k, v in timing.items()}}
