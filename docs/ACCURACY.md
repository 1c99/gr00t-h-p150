# GR00T-H-N1.7 on Tenstorrent p150a: accuracy

Port verdict: **PASS**. `accurate`: 12 PASS; `fast`: 12 PASS.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `6ce4007`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `actions_used_pcc`; relative_error: `actions_used_nrmse`; abs_mm: `psm1_pos_mm_max`; abs_deg: `psm1_rot_deg_max`; abs_unitless: `psm1_gripper_abs_max`, `psm2_gripper_abs_max`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `6ce4007`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the packaged `code/` folder (this repository's `code/` plus the tt-metal modules that `tt-model.yaml` lists under `source.code`), so it is not the hash of `code/` here alone.

## `accurate` profile

12 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | actions_used_pcc | 0.999954 | 4.611e-05 | 0.0004426 | 0.0006738 | PASS |  |
| gate | actions_used_nrmse | 0.0103582 | 0.01036 | 0.02986 | 0.04679 | PASS |  |
| gate | psm1_pos_mm_max | 0.372626 mm | 0.3726 | 1.181 | 1.872 | PASS |  |
| gate | psm1_rot_deg_max | 0.76391 deg | 0.7639 | 2.311 | 3.566 | PASS |  |
| gate | psm1_gripper_abs_max | 0.0151742 | 0.01517 | 0.03262 | 0.05093 | PASS |  |
| gate | psm2_gripper_abs_max | 0.0104285 | 0.01043 | 0.02435 | 0.03853 | PASS |  |
| heldout | actions_used_pcc | 0.999903 | 9.662e-05 | 0.0005164 | 0.0007846 | PASS |  |
| heldout | actions_used_nrmse | 0.0157148 | 0.01571 | 0.03222 | 0.05033 | PASS |  |
| heldout | psm1_pos_mm_max | 1.23931 mm | 1.239 | 1.582 | 2.472 | PASS |  |
| heldout | psm1_rot_deg_max | 0.670031 deg | 0.67 | 2.765 | 4.248 | PASS |  |
| heldout | psm1_gripper_abs_max | 0.00833893 | 0.008339 | 0.04768 | 0.07353 | PASS |  |
| heldout | psm2_gripper_abs_max | 0.00729987 | 0.0073 | 0.04147 | 0.06421 | PASS |  |

## `fast` profile

12 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gate | actions_used_pcc | 0.999804 | 0.0001962 | 0.0004426 | 0.0006738 | PASS |  |
| gate | actions_used_nrmse | 0.0200584 | 0.02006 | 0.02986 | 0.04679 | PASS |  |
| gate | psm1_pos_mm_max | 1.10627 mm | 1.106 | 1.181 | 1.872 | PASS |  |
| gate | psm1_rot_deg_max | 1.0603 deg | 1.06 | 2.311 | 3.566 | PASS |  |
| gate | psm1_gripper_abs_max | 0.0274898 | 0.02749 | 0.03262 | 0.05093 | PASS |  |
| gate | psm2_gripper_abs_max | 0.0108383 | 0.01084 | 0.02435 | 0.03853 | PASS |  |
| heldout | actions_used_pcc | 0.999753 | 0.0002465 | 0.0005164 | 0.0007846 | PASS |  |
| heldout | actions_used_nrmse | 0.0277156 | 0.02772 | 0.03222 | 0.05033 | PASS |  |
| heldout | psm1_pos_mm_max | 1.77837 mm | 1.778 | 1.582 | 2.472 | PASS |  |
| heldout | psm1_rot_deg_max | 1.07633 deg | 1.076 | 2.765 | 4.248 | PASS |  |
| heldout | psm1_gripper_abs_max | 0.0229318 | 0.02293 | 0.04768 | 0.07353 | PASS |  |
| heldout | psm2_gripper_abs_max | 0.0115609 | 0.01156 | 0.04147 | 0.06421 | PASS |  |

## Disclosures

- The CPU references ran with torch `2.7.1+cpu`: NVIDIA's GR00T-H code pins torch 2.7.1 (with transformers 4.57.3 and diffusers 0.35.1); the references run it in that environment, everything else in the canonical one.

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.attempt1.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.attempt1.log)
- [`cleanroom-v2/device.attempt2.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.attempt2.log)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run uses two Python environments and one checkout: `refs` needs it without uncommitted changes and saves the
inputs and reference outputs under `eval/cache/v2/`, which `device` and `score` read.

- `refs`, the fp32 and bf16 CPU references, runs NVIDIA's own GR00T-H code, not the tt-metal environment: the `python3.10` environment that `code/scripts/make_goldens.py` describes (torch `2.7.1+cpu`, transformers 4.57.3, diffusers 0.35.1, [GR00T-H](https://github.com/NVIDIA-Medtech/GR00T-H) at `d8369db7c85ae0ae9f2cbd08b5ec2ca52d69af55` installed with `pip install --no-deps -e <GR00T-H folder>`), with pandas, pyarrow (below 26, for NumPy 1.x) and av, this repository's `code/` on `PYTHONPATH`, on an x86 CPU with AVX2.
- `device` and `score` run in the tt-metal Python environment with this port installed, on a p150a.

`GR00T_H_DATA` names one data folder. Set it: unset, `fetch_samples.sh` writes to `./data` and the run reads `~/data/gr00t-h-p150`. It holds `GR00T-H-N1.7/` (the checkpoint at its pinned revision), `vlm/Qwen/Qwen3-VL-2B-Instruct/` (config, tokenizer and image processor) and `open-h/`, which `fetch_samples.sh` writes. `device` takes the weights from `GR00T_H_WEIGHTS_DIR` and `GR00T_H_QWEN_DIR`, else the Hub.

The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export GR00T_H_DATA=<data folder>
bash code/scripts/fetch_samples.sh
hf download nvidia/GR00T-H-N1.7 --revision 04938f866d67568a28a7ea429216b325768ba834 --local-dir "$GR00T_H_DATA/GR00T-H-N1.7"
hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir "$GR00T_H_DATA/vlm/Qwen/Qwen3-VL-2B-Instruct" --exclude "*.safetensors"
PYTHONPATH=code python code/scripts/cleanroom_v2.py refs     # in the GR00T-H environment
python code/scripts/cleanroom_v2.py device                   # in the tt-metal environment: every profile, then the scores
python code/scripts/cleanroom_v2.py score                    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped. `refs` rewrites `eval/v2/reference_manifest.v2.json` in your checkout and `device` and `score` rewrite `results.json`, so compare your values with the committed ones (`git diff`).
