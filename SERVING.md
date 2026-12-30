# Serving GR00T-H-N1.7 (nvidia/GR00T-H-N1.7) on Blackhole with tt-model-manager

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`, except the shipped sample's)
> and the goldens are not in this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that
> compare with those files (the device accuracy tests, the smoke test with the `tt` backend) need them.
>
> The smoke test runs with the `cpu_fp32` backend. With the `tt` backend (1.2 and `container_smoke.sh`) it still
> stops with `FileNotFoundError`: its limits are read from `code/tt_gr00t_h/tests/test_e2e_device.gates.json`,
> which is not shipped.


This repo is the authoring source of the tt-model container package `1c99/gr00t-h-p150` (`kind: tt-dit-server`,
schema 5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_gr00t_h/server/app.py` the ASGI app
uvicorn runs. Weights are a pinned pointer, never baked into the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unmodified; the backbone uses its `models/tt_dit` Qwen3-VL vision tower and text encoder |
| weights | `nvidia/GR00T-H-N1.7` @ `04938f866d67568a28a7ea429216b325768ba834` (NVIDIA Open Model License, 3B parameters, two safetensors shards); the Qwen3-VL config, tokenizer and image processor from `Qwen/Qwen3-VL-2B-Instruct` @ `89644892e4d85e24eaac8bacfd4f463576704203` (Apache-2.0, small files only) |
| app | `tt_gr00t_h.server.app:app` (uvicorn; the ASGI lifespan downloads or reads the weights, opens the device and uploads them) |
| device recipe | `ttnn.open_mesh_device(MeshShape(1, 1), l1_small_size=32768)`; `TT_DISPATCH_CORE_TYPE=worker` (the default on a card: 11 x 10 grid; the pinned tt-metal does not open a p150 with ETH dispatch) or `eth` (`code/tt_gr00t_h/tt/device.py`) |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| backends | `GR00T_H_BACKEND=tt` (pinned in the manifest) or `cpu_fp32` (the fp32 reference, for hosts without a device) |
| embodiment | `GR00T_H_EMBODIMENT=ucb_dvrk` (UC Berkeley dVRK, left endoscope camera, two PSM arms) |
| trace | `GR00T_H_TRACE=1` (pinned in the manifest): one metal trace per prompt layout, captured on the layout's second request; replays equal the eager graph bit for bit |

## 1. Run on the host (no Docker)

### 1.1 Any machine, `cpu_fp32` backend

```bash
pip install -e ".[server,test]"
GR00T_H_BACKEND=cpu_fp32 \
  python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_gr00t_h.server.app:app &
S=$!
python code/tt_gr00t_h/server/smoke_test.py --url http://127.0.0.1:20102 --wait 900 --expect-backend cpu_fp32
R=$?; kill -TERM $S; wait $S; echo exit=$R
```

### 1.2 One p150

```bash
pip install -e ".[server,test]"            # into a tt-metal python_env at the pin
export PYTHONPATH=$TT_METAL_HOME:$PYTHONPATH  # models.tt_dit
python -m pytest -q -m device code/tt_gr00t_h/tests
GR00T_H_BACKEND=tt GR00T_H_PROFILE=accurate \
  python -m uvicorn --host 127.0.0.1 --port 20102 --lifespan on tt_gr00t_h.server.app:app &
python code/tt_gr00t_h/server/smoke_test.py --url http://127.0.0.1:20102 --wait 1800 --expect-backend tt --profile accurate
```

A process that has opened the p150 holds it until it exits, so start a server in its own process, never from one
that has opened the device.

## 2. Package, serve (Docker)

```bash
TTM=<tt-model-manager checkout>
$TTM/.venv/bin/python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"
tt-model package --container tt-model.yaml --out <out>
bash code/scripts/container_smoke.sh <out>/gr00t-h-p150 20000 --profile accurate
```

This repository's `build_info.json` was recorded before any image was built (`image: null`). The Hugging Face
package `1c99/gr00t-h-p150` carries an image built on 2026-12-25 from tag v0.2.5, recorded in the package's own
`build_info.json`.

## 3. Endpoints

| method, path | body | answer |
|---|---|---|
| `GET /health` | | `{"status": "ok", "model", "device"}` once the model is loaded (`device` is `blackhole:0` or `cpu`), 503 before |
| `GET /info` | | model, version, backend, profile, embodiment, cameras, state keys and widths, action groups, action horizon, weights revision, and the `inputs` / `outputs` blocks of TT-Robotics' policy-server contract (`inputs`: cameras, `state_groups` and `action_groups` with widths, `action_horizon`, image encodings) |
| `GET /demo` | | `{"request": <the shipped sample as a /predict body, seed 0>, "expected": {"actions": <the cpu_fp32 reference chunk>}}`; `tt robotics check` sends it and compares |
| `POST /predict` | `{"images": {"camera_left": "<base64 PNG or JPEG>" or {"rgb8": "<base64 of H x W x 3 uint8>", "height": H, "width": W}}, "state": {"psm1_joints": [7], "psm1_gripper": [1], "psm2_joints": [7], "psm2_gripper": [1], "psm1_pose": [7], "psm2_pose": [7]}, "instruction": "surgical_debridement", "seed": 0}` (`seed` optional) | `{"model", "backend", "profile", "embodiment", "seed", "action_horizon": 50, "actions": {"psm1_pose": [[x, y, z, qx, qy, qz, qw] x 50], "psm1_gripper": [[jaw] x 50], "psm2_pose": ..., "psm2_gripper": ...}, "timing_ms": {...}}` |

Poses are in the robot's frame, xyz in metres, quaternions xyzw; the 50 setpoints cover the next 50 steps at 30 Hz.
The same seed gives the same chunk. `python -m tt_gr00t_h.server.client code/tt_gr00t_h/samples/ucb_565_00060.json`
posts the shipped sample.

A frame sent as `rgb8` (the decoded pixels, row-major RGB) skips the server's PNG decode, about 20 ms of a 1.4 MB
PNG; `python code/scripts/bench_served.py --image-format rgb8` and `client.build_sample_request(..., image_format="rgb8")`
send it. `timing_ms.device` (tt backend) is the model call on the p150: input upload, trace replay, chunk readback.

Errors: 400 for an image that is not base64, not PNG or JPEG, or not 8-bit, or `rgb8` bytes that are not
height x width x 3; 413 for a PNG or JPEG over 8 MiB,
`rgb8` data over 48 MiB or a frame over 4096 pixels a side; 422 for a missing or unknown camera or state key, a state key of the wrong width, a non-finite state value,
an empty instruction, an unknown field or an input layout the port does not run; 500 for a non-finite chunk. Requests run one at a time on the device
(a lock).

Research use only. Not a medical device. Not for a real robot or any hazardous use.
