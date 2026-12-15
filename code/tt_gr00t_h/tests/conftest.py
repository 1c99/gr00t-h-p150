import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tt_gr00t_h.api import ActionChunk
from tt_gr00t_h.host.state_action import Embodiment

torch.set_num_threads(4)

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
SAMPLE = SAMPLES / "ucb_565_00060.json"
HORIZON = 50
STATE_WIDTHS = {"psm1_joints": 7, "psm1_gripper": 1, "psm2_joints": 7, "psm2_gripper": 1, "psm1_pose": 7,
                "psm2_pose": 7}


def _action_cfg(rep: str, state_key):
    eef = rep == "REL_XYZ_ROT6D"
    return {"rep": rep, "type": "EEF" if eef else "NON_EEF", "format": "XYZ_ROT6D" if eef else "DEFAULT",
            "state_key": state_key, "normalization_type": "percentile", "input_rotation_format": "quat",
            "input_quat_order": "xyzw", "reference_rotation_format": "quat", "reference_quat_order": "xyzw",
            "translation_scaling_key": None, "rotation_scaling_key": None, "hold_through_clutch": False}


def write_tiny_checkpoint(d: Path, seed: int = 0) -> Path:
    """processor_config.json, statistics.json and embodiment_id.json with ucb_dvrk's layout and random statistics."""
    rng = np.random.default_rng(seed)
    meanstd = ["psm1_joints", "psm1_gripper", "psm2_joints", "psm2_gripper"]
    mc = {"video": {"delta_indices": [0], "modality_keys": ["camera_left"]},
          "state": {"delta_indices": [0], "modality_keys": list(STATE_WIDTHS), "mean_std_embedding_keys": meanstd,
                    "pass_through_keys": ["psm1_pose", "psm2_pose"], "sin_cos_embedding_keys": None},
          "action": {"delta_indices": list(range(HORIZON)),
                     "modality_keys": ["psm1_pose", "psm1_gripper", "psm2_pose", "psm2_gripper"],
                     "action_configs": [_action_cfg("REL_XYZ_ROT6D", "psm1_pose"), _action_cfg("ABSOLUTE", None),
                                        _action_cfg("REL_XYZ_ROT6D", "psm2_pose"), _action_cfg("ABSOLUTE", None)]},
          "language": {"delta_indices": [0], "modality_keys": ["task"]}}
    proc = {"processor_class": "Gr00tN1d7Processor",
            "processor_kwargs": {"modality_configs": {"ucb_dvrk": mc}, "image_crop_size": [224, 392],
                                 "image_target_size": [236, 414], "use_albumentations": False,
                                 "letter_box_transform": False, "exclude_state": False, "formalize_language": True,
                                 "use_percentiles": True, "clip_outliers": True, "use_relative_action": True,
                                 "apply_sincos_state_encoding": False}}

    def stats(shape):
        return {"mean": rng.normal(size=shape).tolist(), "std": rng.uniform(0.1, 2.0, size=shape).tolist()}

    statistics = {"ucb_dvrk": {"state": {k: stats((w,)) for k, w in STATE_WIDTHS.items()},
                               "action": {"psm1_pose": stats((HORIZON, 3)), "psm1_gripper": stats((HORIZON, 1)),
                                          "psm2_pose": stats((HORIZON, 3)), "psm2_gripper": stats((HORIZON, 1))}}}
    d.mkdir(parents=True, exist_ok=True)
    (d / "processor_config.json").write_text(json.dumps(proc))
    (d / "statistics.json").write_text(json.dumps(statistics))
    (d / "embodiment_id.json").write_text(json.dumps({"ucb_dvrk": 5}))
    return d


@pytest.fixture
def tiny_checkpoint(tmp_path):
    return write_tiny_checkpoint(tmp_path / "ckpt")


@pytest.fixture
def embodiment(tiny_checkpoint):
    return Embodiment.load(tiny_checkpoint, "ucb_dvrk")


def unit_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def sample_state(rng=None) -> dict:
    rng = rng or np.random.default_rng(1)
    s = {k: rng.normal(size=w).astype(np.float32) for k, w in STATE_WIDTHS.items()}
    for k in ("psm1_pose", "psm2_pose"):
        s[k][3:7] = unit_quat(rng)
    return s


class StubProcessor:
    def __init__(self, emb):
        self.emb = emb


class StubPolicy:
    """Gr00tH's call contract without weights: a deterministic chunk from the seed, the state and the image."""

    backend, profile, embodiment = "cpu_fp32", "accurate", "ucb_dvrk"

    def __init__(self, emb):
        self.processor = StubProcessor(emb)
        self.calls = []

    def __call__(self, frames, state, instruction, seed=None, noise=None):
        self.calls.append({"frames": frames, "state": state, "instruction": instruction, "seed": seed})
        rng = np.random.default_rng(0 if seed is None else seed)
        normalized = rng.normal(size=(HORIZON, 132)).astype(np.float32) * 0.1
        normalized[:, 3:9] = [1, 0, 0, 0, 1, 0]
        normalized[:, 13:19] = [1, 0, 0, 0, 1, 0]
        actions = self.processor.emb.decode(normalized, state)
        return ActionChunk(actions=actions, normalized=normalized, seed=seed, timing_ms={"model": 1.0})


@pytest.fixture
def stub_policy(embodiment):
    return StubPolicy(embodiment)


def png_b64(w=64, h=48, mode="RGB", fmt="PNG") -> str:
    buf = io.BytesIO()
    Image.new(mode, (w, h), 128 if mode != "RGB" else (128, 64, 32)).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def real_dirs():
    w, q = os.environ.get("GR00T_H_WEIGHTS_DIR"), os.environ.get("GR00T_H_QWEN_DIR")
    return (Path(w), Path(q)) if w and q else None


needs_real = pytest.mark.skipif(real_dirs() is None, reason="GR00T_H_WEIGHTS_DIR and GR00T_H_QWEN_DIR not set")
