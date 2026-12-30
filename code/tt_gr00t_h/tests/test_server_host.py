import base64
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_gr00t_h.server import app as server
from tt_gr00t_h.server import client
from tt_gr00t_h.tests.conftest import HORIZON, SAMPLE, STATE_WIDTHS, png_b64, sample_state


@pytest.fixture
def api(stub_policy):
    server.STATE["model"] = stub_policy
    with TestClient(server.app) as c:
        yield c
    server.STATE.clear()


def body(raw_state=None, **over):
    raw_state = raw_state or sample_state()
    b = {"images": {"camera_left": png_b64()}, "state": {k: v.tolist() for k, v in raw_state.items()},
         "instruction": "surgical_debridement", "seed": 3}
    b.update(over)
    return b


def test_health_and_info(api):
    assert api.get("/health").json() == {"status": "ok", "model": server.MODEL, "device": "cpu"}
    info = api.get("/info").json()
    assert info["backend"] == "cpu_fp32" and info["profile"] == "accurate" and info["embodiment"] == "ucb_dvrk"
    assert info["cameras"] == ["camera_left"] and info["state"] == STATE_WIDTHS and info["action_horizon"] == HORIZON
    assert info["actions"] == ["psm1_pose", "psm1_gripper", "psm2_pose", "psm2_gripper"]
    assert len(info["revision"]) == 40
    assert info["notes"][0] == "Research use only. Not for a real robot or any hazardous use."


def test_info_carries_the_tt_robotics_inputs_block(api, stub_policy):
    """TT-Robotics' policy-server contract (docs/POLICY-SERVER.md): `inputs` names the cameras, the state groups and
    the action groups with their widths, and the horizon; a /predict answer has exactly those shapes."""
    inputs = api.get("/info").json()["inputs"]
    assert {"cameras", "state_groups", "action_groups", "action_horizon"} <= set(inputs)
    assert inputs["cameras"] == ["camera_left"] and inputs["frames_per_camera"] == 1
    assert inputs["state_groups"] == STATE_WIDTHS and inputs["action_horizon"] == HORIZON
    out = api.post("/predict", json=body()).json()
    assert {k: np.shape(v) for k, v in out["actions"].items()} == {
        k: (inputs["action_horizon"], w) for k, w in inputs["action_groups"].items()}


def test_demo_request_passes_and_names_its_reference(api, stub_policy):
    demo = api.get("/demo").json()
    ref = json.loads(server.REFERENCE.read_text())
    assert demo["expected"]["actions"] == ref["actions"] and demo["request"]["seed"] == ref["seed"] == 0
    assert demo["request"] == client.build_sample_request(SAMPLE, seed=0)
    assert api.post("/predict", json=demo["request"]).status_code == 200


def rgb8_body(a: np.ndarray, **over) -> dict:
    img = {"rgb8": base64.b64encode(a.tobytes()).decode(), "height": a.shape[0], "width": a.shape[1], **over}
    return body(images={"camera_left": img})


def test_rgb8_pixels_reach_the_policy_unchanged(api, stub_policy):
    a = np.random.default_rng(0).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    assert api.post("/predict", json=rgb8_body(a)).status_code == 200
    np.testing.assert_array_equal(stub_policy.calls[-1]["frames"]["camera_left"], a)


def test_rgb8_of_the_sample_equals_its_png_decode(api, stub_policy):
    req = client.build_sample_request(SAMPLE, seed=0, image_format="rgb8")
    assert api.post("/predict", json=client.build_sample_request(SAMPLE, seed=0)).status_code == 200
    assert api.post("/predict", json=req).status_code == 200
    png, raw = (c["frames"]["camera_left"] for c in stub_policy.calls[-2:])
    assert png.shape == (960, 1280, 3)
    np.testing.assert_array_equal(raw, png)


@pytest.mark.parametrize("over,status", [({"height": 47}, 400), ({"rgb8": "%%%"}, 400), ({"height": 0}, 422),
                                         ({"height": 5000, "width": 1}, 413), ({"depth": 3}, 422)])
def test_bad_rgb8_frames_are_refused(api, stub_policy, over, status):
    a = np.zeros((48, 64, 3), np.uint8)
    r = api.post("/predict", json=rgb8_body(a, **over))
    assert r.status_code == status, r.text
    assert not stub_policy.calls


def test_starting_server_answers_503():
    server.STATE.clear()
    c = TestClient(server.app)
    assert c.get("/health").status_code == 503
    assert c.post("/predict", json=body()).status_code == 503


def test_predict_returns_the_policy_chunk(api, stub_policy):
    state = sample_state()
    r = api.post("/predict", json=body(state))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["seed"] == 3 and out["action_horizon"] == HORIZON and out["embodiment"] == "ucb_dvrk"
    assert {k: np.shape(v) for k, v in out["actions"].items()} == {
        "psm1_pose": (HORIZON, 7), "psm1_gripper": (HORIZON, 1), "psm2_pose": (HORIZON, 7), "psm2_gripper": (HORIZON, 1)}
    want = stub_policy(None, state, "", seed=3).actions
    for k, v in want.items():
        np.testing.assert_allclose(out["actions"][k], v, rtol=0, atol=1e-6)
    call = stub_policy.calls[0]
    assert call["instruction"] == "surgical_debridement" and call["seed"] == 3
    assert call["frames"]["camera_left"].shape == (48, 64, 3) and call["frames"]["camera_left"].dtype == np.uint8
    assert all(math.isfinite(v) for v in out["timing_ms"].values()) and "model_call" in out["timing_ms"]
    assert "device" not in out["timing_ms"], "the cpu_fp32 backend has no device time"


def test_seed_is_optional(api, stub_policy):
    b = body()
    del b["seed"]
    assert api.post("/predict", json=b).status_code == 200
    assert stub_policy.calls[-1]["seed"] is None


@pytest.mark.parametrize("image", [png_b64(mode="L"), png_b64(mode="RGBA"), png_b64(fmt="JPEG")])
def test_accepted_image_encodings_become_rgb(api, stub_policy, image):
    assert api.post("/predict", json=body(images={"camera_left": image})).status_code == 200
    assert stub_policy.calls[-1]["frames"]["camera_left"].shape == (48, 64, 3)


def _bad_cases():
    s = sample_state()
    st = {k: v.tolist() for k, v in s.items()}
    return {
        "not_base64": ({"images": {"camera_left": "%%%"}}, 400),
        "not_an_image": ({"images": {"camera_left": base64.b64encode(b"hello").decode()}}, 400),
        "gif": ({"images": {"camera_left": png_b64(fmt="GIF")}}, 400),
        "16_bit": ({"images": {"camera_left": png_b64(mode="I;16")}}, 400),
        "missing_camera": ({"images": {}}, 422),
        "unknown_camera": ({"images": {"camera_left": png_b64(), "camera_right": png_b64()}}, 422),
        "missing_state_key": ({"state": {k: v for k, v in st.items() if k != "psm1_pose"}}, 422),
        "unknown_state_key": ({"state": {**st, "psm3_pose": [0.0]}}, 422),
        "wrong_state_width": ({"state": {**st, "psm1_gripper": [0.0, 1.0]}}, 422),
        "empty_instruction": ({"instruction": "  "}, 422),
        "extra_field": ({"noise": [0.0]}, 422),
    }


@pytest.mark.parametrize("case", list(_bad_cases()))
def test_bad_requests_are_4xx(api, stub_policy, case):
    over, status = _bad_cases()[case]
    r = api.post("/predict", json=body(**over))
    assert r.status_code == status, (case, r.text)
    assert not stub_policy.calls


def test_non_finite_state_is_rejected(api, stub_policy):
    b = body()
    b["state"]["psm1_gripper"] = [float("nan")]
    r = api.post("/predict", content=json.dumps(b), headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and not stub_policy.calls


def test_oversize_image_is_413(api, monkeypatch):
    monkeypatch.setattr(server, "MAX_BYTES", 100)
    assert api.post("/predict", json=body()).status_code == 413


def test_non_finite_chunk_is_500(api, stub_policy, monkeypatch):
    def boom(*a, **k):
        raise FloatingPointError("non-finite action chunk")

    monkeypatch.setattr(stub_policy, "__call__", boom, raising=False)
    server.STATE["model"] = type("P", (), {"__call__": boom, "processor": stub_policy.processor,
                                           "backend": "tt", "profile": "fast"})()
    assert api.post("/predict", json=body()).status_code == 500


def test_unported_prompt_layout_is_422(api, stub_policy):
    def unported(*a, **k):
        raise NotImplementedError("several vision blocks need cu_seqlens windows")

    server.STATE["model"] = type("P", (), {"__call__": unported, "processor": stub_policy.processor,
                                           "backend": "tt", "profile": "fast"})()
    r = api.post("/predict", json=body())
    assert r.status_code == 422 and "cu_seqlens" in r.json()["detail"]


def test_mesh_shape():
    assert server.parse_mesh_shape("1x1") == (1, 1)
    assert server.parse_mesh_shape("(1, 1)") == (1, 1)
    for bad in ("1x2", "2", "abc"):
        with pytest.raises(ValueError):
            server.parse_mesh_shape(bad)


def test_client_builds_the_sample_request():
    b = client.build_sample_request(SAMPLE)
    s = json.loads(SAMPLE.read_text())
    assert set(b) == {"images", "state", "instruction", "seed"} and b["seed"] == s["seed"]
    assert {k: len(v) for k, v in b["state"].items()} == STATE_WIDTHS
    assert base64.b64decode(b["images"]["camera_left"])[:4] == b"\x89PNG"


def test_client_reports_no_server():
    code, out = client.get("http://127.0.0.1:9", "/health", timeout=2)
    assert code == 0 and "error" in out


def test_smoke_errors_metric():
    sys.path.insert(0, str(SAMPLE.parents[1] / "server"))
    import smoke_test

    ref = {"psm1_pose": [[0, 0, 0, 0, 0, 0, 1]], "psm1_gripper": [[0.5]], "psm2_pose": [[0, 0, 0, 0, 0, 0, 1]]}
    rot = [0, 0, math.sin(math.radians(1)), math.cos(math.radians(1))]  # 2 degrees about z
    got = {"psm1_pose": [[0.001, 0, 0, *rot]], "psm1_gripper": [[0.75]], "psm2_pose": [[1.0, 0, 0, 0, 0, 0, 1]]}
    e = smoke_test.errors(got, ref)
    assert e["pos_mm"] == pytest.approx(1.0) and e["rot_deg"] == pytest.approx(2.0, abs=1e-6)
    assert e["other"] == pytest.approx(0.25)
    limits = smoke_test.tt_limits()
    assert 0 < limits["pos_mm"] < 10 and 0 < limits["rot_deg"] < 10 and 0 < limits["other"] < 1


def test_smoke_checks_the_width_of_every_row():
    sys.path.insert(0, str(SAMPLE.parents[1] / "server"))
    import smoke_test

    assert smoke_test.chunk_shapes({"g": [[1.0], [2.0]]}) == {"g": (2, [1])}
    assert smoke_test.chunk_shapes({"g": [[1.0], [2.0, 3.0]]}) == {"g": (2, [1, 2])}
    assert smoke_test.chunk_shapes({"g": []}) == {"g": (0, [])}


def test_app_imports_without_ttnn():
    code = "import sys; import tt_gr00t_h.server.app; assert 'ttnn' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
