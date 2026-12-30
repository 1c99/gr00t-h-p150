**Research use only. Not a medical device. Not for a real robot or any hazardous use.**

# GR00T-H-N1.7 on Tenstorrent p150a

NVIDIA's GR00T-H-N1.7 surgical vision-language-action policy running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/gr00t-h-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/gr00t-h-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Takes one observation of the UC Berkeley dVRK embodiment (`ucb_dvrk`): the left endoscope frame, the joint and Cartesian state of two PSM arms, and an instruction.
- Returns a chunk of 50 future actions at 30 Hz: absolute PSM poses (xyz in metres, quaternion xyzw) and jaw angles. The same seed gives the same chunk.
- Runs the TTNN port on the p150a (`tt`, traced) or the fp32 reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (bfloat8_b action-head weights, HiFi2 matmuls) and `accurate` (bf16, HiFi4, the default).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Action chunk, device trace replay (p50, N=50) | 65.5 | 68.8 | ms |
| Traced call with input upload and action readback (p50, N=50) | 66.7 | 69.9 | ms |
| Device eager graph, inputs on the device (p50, N=50) | 71.8 | 74.1 | ms |
| Python `Gr00tH(...)` call, traced (p50, N=50) | 70.0 | 72.7 | ms |
| Served `POST /predict`, client wall (p50, N=50) | 99.1 | 102.3 | ms |
| Served `POST /predict`, PNG frame, client wall (p50, N=50; PNG and rgb8 alternating, shared host, 2026-12-19) | 120.3 | 127.0 | ms |
| Served `POST /predict`, raw `rgb8` frame, client wall (p50, N=50; PNG and rgb8 alternating, shared host, 2026-12-19) | 103.2 | 109.7 | ms |

Source: [`fde_contract/served/served.paired.accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/fde_contract/served/served.paired.accurate.jsonl), [`fde_contract/served/served.paired.fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/fde_contract/served/served.paired.fast.jsonl), [`speed/p150_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_accurate.jsonl), [`speed/p150_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_fast.jsonl), [`speed/p150_served_accurate.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_served_accurate.jsonl), [`speed/p150_served_fast.jsonl`](packaging/evidence/p150/wavefive-r7-9700x/speed/p150_served_fast.jsonl) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/gr00t-h-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/gr00t-h-p150
cd gr00t-h-p150
pip install -e ".[server]"
```

**Run.**

```python
import json
import numpy as np
from PIL import Image
from tt_gr00t_h import Gr00tH

s = json.load(open("code/tt_gr00t_h/samples/ucb_565_00060.json"))
frame = np.asarray(Image.open("code/tt_gr00t_h/samples/ucb_565_00060.png").convert("RGB"))
state = {k: np.asarray(v, np.float32) for k, v in s["state"].items()}
policy = Gr00tH.from_pretrained(backend="cpu_fp32")   # backend="tt" on a p150a
print(policy({"camera_left": frame}, state, s["instruction"], seed=0).actions["psm1_pose"].shape)   # (50, 7)
```

**Serve.**

```bash
GR00T_H_BACKEND=tt GR00T_H_TRACE=1 python -m uvicorn --port 20000 --lifespan on tt_gr00t_h.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 12 | 12 | 0 | 0 | 0 | 0 |
| `fast` | 12 | 12 | 0 | 0 | 0 | 0 |

Port verdict: **PASS** (no row failed, and at least one passed). Scored on 2026-12-15 on the test PC's p150a, code at `6ce4007`.

The speed numbers above come from separate runs, not from this check. Commit hashes on this page (for example `6ce4007`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the packaged `code/` folder (this repository's `code/` plus the tt-metal modules that `tt-model.yaml` lists under `source.code`), so it is not the hash of `code/` here alone.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. Not a medical device. Not for a real robot or any hazardous use. Not for patient care. NVIDIA describes the released policy as a research model.
- One embodiment, `ucb_dvrk`, with the left camera only. The host decoder refuses an embodiment it does not port.
- Batch 1. Each prompt layout builds its own device constants on first use, and with trace on one trace is live at a time.
- Agreement with fp32 was measured on six observations of one task. No rollout ran, so task success was not measured.
- On an x86 host the package refuses the scalar ATen CPU kernels (`ATEN_CPU_CAPABILITY=default`). Hosts that are not x86 were not compared.

## Citation

Cite the upstream release: NVIDIA, [GR00T-H-N1.7](https://huggingface.co/nvidia/GR00T-H-N1.7) (model) and
[NVIDIA-Medtech/GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H) (code). Papers cited on the original model card:
[Open-H-Embodiment: A Large-Scale Dataset for Enabling Foundation Models in Medical Robotics](https://arxiv.org/abs/2604.21017)
and the [GR00T N1 white paper](https://arxiv.org/abs/2503.14734).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [nvidia/GR00T-H-N1.7](https://huggingface.co/nvidia/GR00T-H-N1.7) at commit
  `04938f866d67568a28a7ea429216b325768ba834`, and the Qwen3-VL configuration, tokenizer and image-processor files of
  [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) at commit
  `89644892e4d85e24eaac8bacfd4f463576704203`, from Hugging Face the first time it runs.
- **Built on NVIDIA Cosmos.** GR00T-H-N1.7 uses [nvidia/Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)
  as its vision-language backbone.
- **Upstream terms.** GR00T-H-N1.7 is released under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
  ([model card](https://huggingface.co/nvidia/GR00T-H-N1.7)). The Qwen3-VL files are Apache-2.0. Your use of the
  weights is governed by those terms.
- **Download.** Log in with your own Hugging Face account, accept any terms shown on the model page, then download:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download nvidia/GR00T-H-N1.7 --revision 04938f866d67568a28a7ea429216b325768ba834
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The sample frame and state are from the UC Berkeley DVRK Surgical Debridement Dataset (Open-H
  Embodiment), CC BY 4.0. See [NOTICE](NOTICE) and `code/tt_gr00t_h/samples/README.md`.
