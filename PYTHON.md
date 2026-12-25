# Python API: GR00T-H-N1.7 (nvidia/GR00T-H-N1.7) on Blackhole

> **Release v0.2.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`, except the shipped sample's)
> and the goldens are not in this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that
> compare with those files (the device accuracy tests, the smoke test with the `tt` backend) need them.


Use this API from Python code (a robot control loop, a notebook, an offline evaluation). You do not need the HTTP
server: the server calls the same `Gr00tH` object once per request.

## Install

The `tt` backend needs an environment that already has `ttnn` (a tt-metal `python_env` at
`18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container); it also imports tt-metal's
`models.tt_dit` Qwen3-VL modules, so the tt-metal root must be on `PYTHONPATH`. The `cpu_fp32` backend needs only
PyTorch, torchvision and transformers. From the root of the model repository (the directory that holds
`pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_gr00t_h.server.app`, see `SERVING.md`) | `server` |
| host tests (no device): `python -m pytest -q code/tt_gr00t_h/tests -m "not device"` | `server,test` |
| device tests: `python -m pytest -q -m device code/tt_gr00t_h/tests` | `test` |
| `code/scripts/make_sample_refs.py`, `fetch_samples.sh` data | `data` |

Weights: `nvidia/GR00T-H-N1.7` (NVIDIA Open Model License) at `04938f866d67568a28a7ea429216b325768ba834`, and the
Qwen3-VL config, tokenizer and image processor from `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0) at
`89644892e4d85e24eaac8bacfd4f463576704203` (only the small config and tokenizer files are downloaded). Both come from
the Hub on first use, or from `GR00T_H_WEIGHTS_DIR` and `GR00T_H_QWEN_DIR`.

## Quickstart

```python
import json
import numpy as np
from PIL import Image
from tt_gr00t_h import Gr00tH

sample = json.load(open("code/tt_gr00t_h/samples/ucb_565_00060.json"))
frame = np.asarray(Image.open("code/tt_gr00t_h/samples/ucb_565_00060.png").convert("RGB"))
state = {k: np.asarray(v, np.float32) for k, v in sample["state"].items()}
policy = Gr00tH.from_pretrained(backend="tt", profile="accurate")   # opens the p150
chunk = policy({"camera_left": frame}, state, "surgical_debridement", seed=0)
policy.close()                   # frees the device buffers and closes the p150
chunk.actions["psm1_pose"]       # (50, 7) absolute tool-tip pose: xyz in metres + quaternion xyzw
chunk.actions["psm1_gripper"]    # (50, 1) jaw angle
```

`examples/quickstart.py` runs this on the shipped sample and writes `examples/output/quickstart.json`;
`--backend cpu_fp32` runs the fp32 reference on any machine.

## `Gr00tH.from_pretrained(backend=None, profile=None, embodiment=None, weights_dir=None, qwen_dir=None, device=None, traced=None)`

| argument | meaning |
|---|---|
| `backend` | `tt` (the TTNN port on the open `device`) or `cpu_fp32` (fp32 CPU reference); default `$GR00T_H_BACKEND`, else `tt` |
| `profile` | `accurate` or `fast` (see the card for the precision of each); default `$GR00T_H_PROFILE`, else `accurate` |
| `embodiment` | `ucb_dvrk`, the one embodiment checked against upstream outputs; default `$GR00T_H_EMBODIMENT` |
| `weights_dir`, `qwen_dir` | local copies of the two weight repos; default `$GR00T_H_WEIGHTS_DIR`, `$GR00T_H_QWEN_DIR`, else the Hub |
| `device` | `tt` only: an open device (`tt_gr00t_h.tt.device.open_p150()`), which the caller then owns and closes; default `None`: the policy opens the p150 itself and `policy.close()` closes it |
| `traced` | `tt` only: run each prompt layout as one metal trace (the first call compiles, the second captures, later calls replay; the result equals the eager call bit for bit). A device the policy opens gets the trace region; a passed `device` needs `open_p150(trace_region_size=tt_gr00t_h.tt.pipeline.TRACE_REGION_SIZE)`. At most one trace is live, so alternating between two prompt layouts captures again on each switch; default `$GR00T_H_TRACE == "1"` |

## `policy(frames, state, instruction, seed=None, noise=None) -> ActionChunk`

| input | meaning |
|---|---|
| `frames` | `{"camera_left": (H, W, 3) uint8 RGB}`, the left endoscope frame (the checkpoint's `ucb_dvrk` config uses one camera) |
| `state` | `psm1_joints` (7), `psm1_gripper` (1), `psm2_joints` (7), `psm2_gripper` (1): joint angles and jaws; `psm1_pose`, `psm2_pose` (7): current tool-tip pose, xyz + quaternion xyzw, the reference the relative actions are added to |
| `instruction` | the task text, lower-cased and stripped of punctuation as upstream does (`surgical_debridement` for the UCB data) |
| `seed`, `noise` | the flow-matching start: a seeded standard normal `(1, 50, 132)`, or an explicit tensor; the same seed gives the same chunk |

| `ActionChunk` field | meaning |
|---|---|
| `actions` | `{psm1_pose: (50, 7), psm1_gripper: (50, 1), psm2_pose: (50, 7), psm2_gripper: (50, 1)}` absolute setpoints for the next 50 steps (30 Hz) |
| `normalized` | `(50, 132)` the model output before decoding |
| `seed` | the seed used (drawn at random when none was given) |
| `timing_ms` | `preprocess`, `model`, `decode` |

The model zeroes the robot state for `ucb_dvrk` (trained with state dropout 1.0), so the joint angles do not change
the chunk; the poses still set the reference frame of the relative actions. A non-finite chunk raises
`FloatingPointError`; a missing camera or state key raises `KeyError`.

Research use only. Not a medical device, and the actions are not for controlling a robot on a patient.
