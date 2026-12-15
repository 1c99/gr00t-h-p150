"""Comparison metrics shared by the device tests, the stage script and the gates."""

from __future__ import annotations

import torch


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def nrmse(a: torch.Tensor, golden: torch.Tensor) -> float:
    """rmse / std(golden): catches a constant or scaled output that PCC misses."""
    a, g = a.double().flatten(), golden.double().flatten()
    return float(((a - g) ** 2).mean().sqrt() / g.std())


def compare(a: torch.Tensor, golden: torch.Tensor) -> dict:
    a = a.reshape(golden.shape)
    return {"pcc": pcc(a, golden), "nrmse": nrmse(a, golden), "max_abs": float((a.double() - golden.double()).abs().max())}


def action_errors(actions: dict, golden: dict) -> dict:
    """Worst deviation of decoded absolute actions from the golden ones over the chunk, per action group: position in
    mm (poses are in metres) and orientation in degrees for 7-wide pose groups, absolute error for the others."""
    import numpy as np

    out = {}
    for k, v in actions.items():
        a = np.asarray(v, np.float64).reshape(-1, np.shape(v)[-1])
        g = np.asarray(golden[k], np.float64).reshape(a.shape)
        if a.shape[-1] == 7:
            dot = np.abs(np.sum(a[:, 3:] * g[:, 3:], axis=1)) / (np.linalg.norm(a[:, 3:], axis=1) *
                                                                 np.linalg.norm(g[:, 3:], axis=1))
            out[k] = {"pos_mm_max": float(np.linalg.norm(a[:, :3] - g[:, :3], axis=1).max() * 1e3),
                      "rot_deg_max": float(np.degrees(2 * np.arccos(np.clip(dot, 0.0, 1.0))).max())}
        else:
            out[k] = {"abs_max": float(np.abs(a - g).max())}
    return out
