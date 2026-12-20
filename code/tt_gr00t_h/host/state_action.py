"""State normalisation and action decoding of one embodiment, from the checkpoint's processor_config.json and
statistics.json.

Written from GR00T-H's StateActionProcessor (gr00t/data/state_action/state_action_processor.py, pose.py, utils.py;
Apache-2.0) for the representations ucb_dvrk uses, the one embodiment checked against upstream goldens: mean-std
and pass-through state groups; mean-std ABSOLUTE and REL_XYZ_ROT6D (quaternion reference, quaternion output, no
motion scaling) action groups. Any other representation raises at load, so an unported embodiment fails loudly
instead of decoding wrongly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROT6D_DIM = 9  # xyz + the first two rotation-matrix columns


@dataclass(frozen=True)
class ActionGroup:
    key: str
    rep: str
    kind: str
    fmt: str
    norm: str
    state_key: str | None
    dim: int  # width in the normalised action vector


@dataclass
class Embodiment:
    tag: str
    projector: int
    cameras: tuple[str, ...]
    state_keys: tuple[str, ...]  # model input order, pass-through keys removed
    pass_through: tuple[str, ...]
    actions: tuple[ActionGroup, ...]
    horizon: int
    language_key: str
    stats: dict
    formalize_language: bool

    @property
    def action_width(self) -> int:
        return sum(g.dim for g in self.actions)

    @classmethod
    def load(cls, checkpoint: str | Path, tag: str) -> "Embodiment":
        d = Path(checkpoint)
        proc = json.loads((d / "processor_config.json").read_text())["processor_kwargs"]
        if tag not in proc["modality_configs"]:
            raise KeyError(f"embodiment {tag!r} is not in the checkpoint's processor config")
        mc = proc["modality_configs"][tag]
        stats = json.loads((d / "statistics.json").read_text())[tag]
        ids = json.loads((d / "embodiment_id.json").read_text())
        if not proc.get("use_relative_action"):
            raise NotImplementedError("use_relative_action=False is not ported")
        st = mc["state"]
        pt = tuple(st.get("pass_through_keys") or ())
        other = [k for k in st["modality_keys"] if k not in pt and k not in (st.get("mean_std_embedding_keys") or ())]
        if other or st.get("sin_cos_embedding_keys") or proc.get("apply_sincos_state_encoding"):
            raise NotImplementedError(f"{tag}: min-max or sin-cos state groups {other} are not ported")
        groups = []
        for key, ac in zip(mc["action"]["modality_keys"], mc["action"]["action_configs"]):
            if ac["rep"] == "REL_XYZ_ROT6D":
                if (ac["type"], ac["format"], ac["input_rotation_format"], ac["reference_rotation_format"]) != (
                        "EEF", "XYZ_ROT6D", "quat", "quat") or ac.get("translation_scaling_key") or ac.get(
                        "rotation_scaling_key"):
                    raise NotImplementedError(f"{tag}.{key}: action config {ac} is not ported")
                dim = ROT6D_DIM
            elif ac["rep"] == "ABSOLUTE" and ac["format"] == "DEFAULT" and ac["normalization_type"] != "minmax":
                dim = len(stats["action"][key]["mean"][0])
            else:
                raise NotImplementedError(f"{tag}.{key}: action config {ac} is not ported")
            groups.append(ActionGroup(key, ac["rep"], ac["type"], ac["format"], ac["normalization_type"],
                                      ac["state_key"], dim))
        return cls(tag=tag, projector=int(ids[tag]), cameras=tuple(mc["video"]["modality_keys"]),
                   state_keys=tuple(k for k in st["modality_keys"] if k not in pt), pass_through=pt,
                   actions=tuple(groups),
                   horizon=len(mc["action"]["delta_indices"]), language_key=mc["language"]["modality_keys"][0],
                   stats=stats, formalize_language=bool(proc["formalize_language"]))

    def state_inputs(self) -> tuple[str, ...]:
        """Every state key an observation must carry (model inputs and pass-through references)."""
        return tuple(dict.fromkeys(self.state_keys + self.pass_through))

    def normalize_state(self, state: dict[str, np.ndarray], width: int) -> np.ndarray:
        """{key: (D,)} raw state -> (width,) float32 model state, zero padded."""
        parts = []
        for key in self.state_keys:
            v = np.asarray(state[key], np.float64)
            p = {k: np.asarray(x, np.float64) for k, x in self.stats["state"][key].items()}
            std = p["std"]
            n = np.where(std != 0, (v - p["mean"]) / np.where(std != 0, std, 1), v)
            parts.append(np.clip(n, -5.0, 5.0).astype(np.float32))
        out = np.zeros(width, np.float32)
        flat = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        out[: flat.size] = flat
        return out

    def action_widths(self) -> dict[str, int]:
        """Width of every decoded action group: xyz + quaternion xyzw for REL_XYZ_ROT6D, else the group's own."""
        return {g.key: 7 if g.rep == "REL_XYZ_ROT6D" else g.dim for g in self.actions}

    def decode(self, normalized: np.ndarray, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """(horizon_max, action_dim) normalised chunk -> {key: (horizon, D)} absolute actions."""
        from scipy.spatial.transform import Rotation

        out, start = {}, 0
        for g in self.actions:
            a = np.asarray(normalized[: self.horizon, start: start + g.dim], np.float32)
            start += g.dim
            p = {k: np.asarray(x, np.float32) for k, x in self.stats["action"][g.key].items()}
            if g.rep == "REL_XYZ_ROT6D":
                xyz = _unnormalize_meanstd(a[:, :3], p)
                rel = np.concatenate([xyz, a[:, 3:]], axis=-1)
                ref = np.asarray(state[g.state_key], np.float64).reshape(-1)
                ref_r = Rotation.from_quat(ref[3:7]).as_matrix()
                res = np.zeros((rel.shape[0], 7), np.float32)
                res[:, :3] = rel[:, :3] + ref[:3]
                abs_r = np.einsum("ij,hjk->hik", ref_r, _rot6d_to_matrix(rel[:, 3:9]))
                res[:, 3:7] = Rotation.from_matrix(abs_r).as_quat()
                out[g.key] = res
            else:
                out[g.key] = _unnormalize_meanstd(a, p)
        return out


def _unnormalize_meanstd(v: np.ndarray, p: dict) -> np.ndarray:
    mean, std = p["mean"], p["std"]
    return np.where(std != 0, v * std + mean, v).astype(np.float32)


def _rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    cols = r6.reshape(-1, 2, 3).transpose(0, 2, 1)
    c1, c2 = cols[:, :, 0], cols[:, :, 1]
    c1 = c1 / np.maximum(np.linalg.norm(c1, axis=1, keepdims=True), 1e-8)
    c2 = c2 - np.sum(c1 * c2, axis=1, keepdims=True) * c1
    c2 = c2 / np.maximum(np.linalg.norm(c2, axis=1, keepdims=True), 1e-8)
    return np.stack([c1, c2, np.cross(c1, c2)], axis=2)
