import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from tt_gr00t_h.host.processor import Processor, center_crop, resize_with_padding
from tt_gr00t_h.host.state_action import Embodiment
from tt_gr00t_h.reference import action_head as AH
from tt_gr00t_h.tests.conftest import HORIZON, SAMPLE, STATE_WIDTHS, needs_real, real_dirs, sample_state

IDENTITY_6D = [1, 0, 0, 0, 1, 0]


def test_embodiment_layout(embodiment):
    e = embodiment
    assert e.tag == "ucb_dvrk" and e.projector == 5 and e.cameras == ("camera_left",) and e.horizon == HORIZON
    assert e.state_keys == ("psm1_joints", "psm1_gripper", "psm2_joints", "psm2_gripper")
    assert set(e.state_inputs()) == set(STATE_WIDTHS)
    assert [(g.key, g.dim) for g in e.actions] == [("psm1_pose", 9), ("psm1_gripper", 1), ("psm2_pose", 9),
                                                   ("psm2_gripper", 1)]
    assert e.action_width == 20


def test_normalize_state_is_clipped_zscore_zero_padded(embodiment):
    s = sample_state()
    s["psm1_gripper"] = np.array([1e6], np.float32)
    out = embodiment.normalize_state(s, 132)
    assert out.shape == (132,) and out.dtype == np.float32 and not out[16:].any()
    st = embodiment.stats["state"]["psm1_joints"]
    z = (s["psm1_joints"] - np.array(st["mean"])) / np.array(st["std"])
    np.testing.assert_allclose(out[:7], np.clip(z, -5, 5), rtol=1e-5)
    assert out[7] == 5.0


def test_decode_identity_rotation_returns_reference_orientation(embodiment):
    s = sample_state()
    n = np.zeros((HORIZON, 132), np.float32)
    n[:, 3:9] = IDENTITY_6D
    n[:, 13:19] = IDENTITY_6D
    out = embodiment.decode(n, s)
    st = embodiment.stats["action"]
    np.testing.assert_allclose(out["psm1_pose"][:, :3], np.array(st["psm1_pose"]["mean"]) + s["psm1_pose"][:3],
                               atol=1e-5)
    for k in ("psm1_pose", "psm2_pose"):
        q = out[k][:, 3:]
        assert abs(abs(q @ s[k][3:7].astype(np.float64)) - 1).max() < 1e-5
    np.testing.assert_allclose(out["psm1_gripper"], st["psm1_gripper"]["mean"], atol=1e-6)


def test_decode_composes_relative_rotation(embodiment):
    s = sample_state()
    rel = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    n = np.zeros((HORIZON, 132), np.float32)
    n[:, 3:9] = rel[:, :2].T.reshape(-1)
    n[:, 13:19] = IDENTITY_6D
    q = embodiment.decode(n, s)["psm1_pose"][0, 3:]
    want = Rotation.from_quat(s["psm1_pose"][3:7]) * Rotation.from_matrix(rel)
    assert (Rotation.from_quat(q) * want.inv()).magnitude() < 1e-5


def test_unported_representation_raises(tiny_checkpoint):
    import json

    p = tiny_checkpoint / "processor_config.json"
    cfg = json.loads(p.read_text())
    cfg["processor_kwargs"]["modality_configs"]["ucb_dvrk"]["action"]["action_configs"][1]["rep"] = "RELATIVE"
    p.write_text(json.dumps(cfg))
    with pytest.raises(NotImplementedError):
        Embodiment.load(tiny_checkpoint, "ucb_dvrk")
    with pytest.raises(KeyError):
        Embodiment.load(tiny_checkpoint, "cmr_versius")


def test_resize_with_padding_and_crop_shapes():
    img = torch.randint(0, 255, (3, 960, 1280), dtype=torch.uint8)
    r = resize_with_padding(img, (236, 414))
    assert r.shape == (3, 236, 414) and r.dtype == torch.uint8
    assert center_crop(r, (224, 392)).shape == (3, 224, 392)
    tall = resize_with_padding(torch.full((3, 400, 100), 200, dtype=torch.uint8), (236, 414))
    assert tall[:, :, :100].max() == 0 and tall[:, :, 200].min() > 0


def _tiny_head(seed=0, dim=32, heads=2, layers=4, cross=16):
    from dataclasses import replace

    from tt_gr00t_h.arch import GR00T_H

    a = replace(GR00T_H.head, dim=dim, heads=heads, head_dim=dim // heads, layers=layers, ff=2 * dim, cross_dim=cross,
                out_dim=24, hidden=24, horizon=6, action_dim=10, state_dim=10, num_embodiments=2, max_seq_len=16)
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: 0.3 * torch.randn(*s, generator=g)  # noqa: E731
    sd = {"vlln.weight": 1 + r(cross), "vlln.bias": r(cross), "dropout_prob_by_embodiment": torch.tensor([1.0, 0.0]),
          "position_embedding.weight": r(a.max_seq_len, dim),
          "model.timestep_encoder.timestep_embedder.linear_1.weight": r(dim, 256),
          "model.timestep_encoder.timestep_embedder.linear_1.bias": r(dim),
          "model.timestep_encoder.timestep_embedder.linear_2.weight": r(dim, dim),
          "model.timestep_encoder.timestep_embedder.linear_2.bias": r(dim),
          "model.proj_out_1.weight": r(2 * dim, dim), "model.proj_out_1.bias": r(2 * dim),
          "model.proj_out_2.weight": r(a.out_dim, dim), "model.proj_out_2.bias": r(a.out_dim)}
    for n, (i, o) in {"state_encoder.layer1": (10, a.hidden), "state_encoder.layer2": (a.hidden, dim),
                      "action_encoder.W1": (10, dim), "action_encoder.W2": (2 * dim, dim),
                      "action_encoder.W3": (dim, dim), "action_decoder.layer1": (a.out_dim, a.hidden),
                      "action_decoder.layer2": (a.hidden, 10)}.items():
        sd[f"{n}.W"], sd[f"{n}.b"] = r(2, i, o), r(2, o)
    for i in range(layers):
        p = f"model.transformer_blocks.{i}."
        kv_in = dim if i % 2 else cross
        sd.update({p + "norm1.linear.weight": r(2 * dim, dim), p + "norm1.linear.bias": r(2 * dim),
                   p + "attn1.to_q.weight": r(dim, dim), p + "attn1.to_q.bias": r(dim),
                   p + "attn1.to_k.weight": r(dim, kv_in), p + "attn1.to_k.bias": r(dim),
                   p + "attn1.to_v.weight": r(dim, kv_in), p + "attn1.to_v.bias": r(dim),
                   p + "attn1.to_out.0.weight": r(dim, dim), p + "attn1.to_out.0.bias": r(dim),
                   p + "ff.net.0.proj.weight": r(2 * dim, dim), p + "ff.net.0.proj.bias": r(2 * dim),
                   p + "ff.net.2.weight": r(dim, 2 * dim), p + "ff.net.2.bias": r(dim)})
    return a, sd


def test_dit_is_equivariant_to_token_order():
    """The device puts the state token after the actions; the DiT must not care where it sits."""
    a, sd = _tiny_head()
    w = AH.HeadWeights(sd, embodiment=1, arch=a)
    g = torch.Generator().manual_seed(1)
    sa = torch.randn(1, a.horizon + 1, a.dim, generator=g)
    vl = torch.randn(1, 8, a.cross_dim, generator=g)
    im = torch.tensor([[False, True, True, True, True, False, False, False]])
    am = torch.ones(1, 8, dtype=torch.bool)
    out = AH.dit(w, sa, vl, 250, (~im) & am, im & am)
    perm = torch.cat([torch.arange(1, a.horizon + 1), torch.tensor([0])])
    out_p = AH.dit(w, sa[:, perm], vl, 250, (~im) & am, im & am)
    torch.testing.assert_close(out_p, out[:, perm], rtol=1e-5, atol=1e-5)


def test_state_dropout_zeroes_the_state():
    a, sd = _tiny_head()
    s = torch.randn(1, 1, 10)
    dropped = AH.state_features(AH.HeadWeights(sd, embodiment=0, arch=a), s)
    torch.testing.assert_close(dropped, AH.state_features(AH.HeadWeights(sd, embodiment=0, arch=a), torch.zeros_like(s)))
    kept = AH.HeadWeights(sd, embodiment=1, arch=a)
    assert not torch.allclose(AH.state_features(kept, s), AH.state_features(kept, torch.zeros_like(s)))


def test_sample_is_deterministic_euler():
    a, sd = _tiny_head()
    w = AH.HeadWeights(sd, embodiment=1, arch=a)
    g = torch.Generator().manual_seed(2)
    hs, noise = torch.randn(1, 8, a.cross_dim, generator=g), torch.randn(1, a.horizon, 10, generator=g)
    im = torch.zeros(1, 8, dtype=torch.bool)
    im[0, 2:6] = True
    stages = {}
    x = AH.sample(w, hs, im, torch.ones(1, 8, dtype=torch.bool), torch.zeros(1, 1, 10), noise, stages)
    assert torch.equal(x, AH.sample(w, hs, im, torch.ones(1, 8, dtype=torch.bool), torch.zeros(1, 1, 10), noise))
    vel = sum(stages[f"step{s}.velocity"] for s in range(a.steps))
    torch.testing.assert_close(x, noise + vel / a.steps)


@needs_real
def test_processor_on_the_shipped_sample():
    import json

    from PIL import Image

    w, q = real_dirs()
    s = json.loads(SAMPLE.read_text())
    proc = Processor(w, q, "ucb_dvrk")
    frame = np.asarray(Image.open(SAMPLE.parent / s["images"]["camera_left"]).convert("RGB"))
    mi = proc({"camera_left": frame}, {k: np.asarray(v, np.float32) for k, v in s["state"].items()}, s["instruction"])
    assert mi.input_ids.shape == (1, 96) and int(mi.image_mask.sum()) == 84
    assert mi.pixel_values.shape == (336, 1536) and mi.image_grid_thw.tolist() == [[1, 14, 24]]
    assert mi.state.shape == (1, 1, 132) and mi.embodiment_id == 5
    with pytest.raises(KeyError):
        proc({}, {}, "x")
