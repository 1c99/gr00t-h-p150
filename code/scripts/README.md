# code/scripts

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the Open-H UCB debridement test episodes 560-565 (CC-BY-4.0, sha256-checked) that the goldens and the device tests read | no |
| `make_goldens.py` | fp32 CPU goldens from NVIDIA's own GR00T-H code (separate Python 3.10 env with the upstream pins, `ATEN_CPU_CAPABILITY=avx2`, x86 hosts only), per stage, with fixed flow-matching noise; the manifest records the MKL and oneDNN settings | no |
| `make_sample_refs.py` | cuts the shipped sample from an episode and writes its `cpu_fp32` reference chunk | no |
| `bf16_yardstick.py` | upstream GR00T-H in bf16 (NVIDIA's own dtype) on the goldens' inputs and noise, against the fp32 goldens (same env as `make_goldens.py`) | no |
| `bf16_decoded.py` | decoded-action errors of the bf16 run, with the package's decoder and metrics | no |
| `stage_device.py` | per-stage PCC / NRMSE of the TTNN port against the goldens, isolated or chained, with an optional weight-noise negative control | yes |
| `e2e_device.py` | end to end through `Gr00tH.__call__` on the gate and held-out splits, plus the negative controls (another observation's noise or image, weight noise) | yes |
| `freeze_gates.py` | writes the two device gates files once, from both profiles' first green runs | no |
| `bench.py` | warm latency: eager graph, graph split by stage, trace replay, traced call, Python API call; traced == eager bitwise | yes |
| `profile_summary.py` | op tables from a device-profiler ops CSV | no |
| `make_demo.py` | renders the sample frame and the predicted tool-tip paths to `media/`, writes `media/ATTRIBUTION.md` | `--backend tt`: yes |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py --expect-backend tt` against it, always stops the container it served with `tt-model stop`, refuses to start over an existing container of the same name | yes |

`source.extra_code` ships `tt_gr00t_h`, `scripts` and `PYTHON.md`.
