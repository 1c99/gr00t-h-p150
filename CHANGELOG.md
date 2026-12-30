# Changelog

All notable changes to gr00t-h-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.7] - 2026-12-31

### Fixed

- The `data` extra now installs `pyarrow<26` (26 and later need NumPy 2). Checked on 2026-12-31 on Linux with Python
  3.12, in clean venvs with the CPU wheels of torch and torchvision installed first and then
  `uv pip install --python <venv python> -e '.[data]'`: before this change no pyarrow was installed and pandas could not
  write a parquet file (no engine), while `make_sample_refs.py` reads parquet files; a plain `pyarrow` got 27.0.0 with numpy 1.26.4 and
  `import pyarrow` failed with `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`; with the pin it got
  25.0.1 and a parquet file was written and read back.
- `docs/PERFORMANCE.md` has the two 2026-12-19 served rows (PNG and raw `rgb8`) that the README and the model card
  already cited, and no longer says every number is of 2026-12-11.
- `docs/ACCURACY.md` says how to reproduce the check: two Python environments and the data folder.
- README and `docs/ACCURACY.md`: `build_info.json`'s `code_sha256` is the hash of the packaged `code/` folder, not of
  this repository's `code/` alone.
- `SERVING.md` said no container image had been built. The Hugging Face package carries one, built on 2026-12-25 from
  v0.2.5. The `/predict` size limits now name `rgb8` separately.

### Changed

- The `/info` notes (`code/tt_gr00t_h/server/app.py`) and `code/tt_gr00t_h/samples/README.md` now say "Research use
  only. Not for a real robot or any hazardous use."; `code/tt_gr00t_h/tests/test_server_host.py` checks the note. The
  container image in the Hugging Face package is unchanged, so its `/info` keeps the old sentence and version 0.2.5.
- Model card Limitations: the research-use sentence about medical use, then "Not for a real robot or any hazardous use."
- `__version__` is 0.2.7, equal to the release tag. Under `code/`, this release changes only
  `tt_gr00t_h/__init__.py`, `tt_gr00t_h/server/app.py`, `tt_gr00t_h/samples/README.md` and
  `tt_gr00t_h/tests/test_server_host.py`.

## [0.2.6] - 2026-12-31

### Changed

- The research-use banner now reads "Research use only. Not a medical device. Not for a real robot or any hazardous use."
  (README, NOTICE, model card, PYTHON.md and SERVING.md). No model or runtime code, number, gate or verdict changed.
- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

## [0.2.5] - 2026-12-25

### Fixed

- README, NOTICE and model card say "Built on NVIDIA Cosmos", as section 3.2 of the NVIDIA Open Model License asks.
  GR00T-H-N1.7 uses Cosmos-Reason2-2B as its vision-language backbone.

## [0.2.4] - 2026-12-25

### Fixed

- `GET /demo` answered 500 and `server/smoke_test.py` stopped with `FileNotFoundError` before its first `/predict`:
  `code/tt_gr00t_h/samples/ucb_565_00060.reference.json`, the sample's fp32 CPU reference output, was left out of the
  release. It ships now. No model or runtime code changes.

### Known issues

- With the `tt` backend the smoke test still stops with `FileNotFoundError`, because its limits are read from
  `code/tt_gr00t_h/tests/test_e2e_device.gates.json`, which is not shipped (`SERVING.md`).

## [0.2.3] - 2026-12-20

### Changed

- The server follows TT-Robotics' policy-server contract: `/info` carries the `inputs` block (cameras, state and
  action groups with widths, horizon) and an `outputs` block, `GET /demo` returns the shipped sample request with its
  fp32 CPU reference chunk, `/health` names the model and the device, and `timing_ms.device` reports the p150 part of
  a call. `tt robotics check` (TT-Robotics 2.1.0b2) now passes in both profiles; it failed on `info.inputs`
  (`packaging/evidence/p150/wavefive-r7-9700x/fde_contract/`).
- A camera frame can be sent as raw pixels, `{"rgb8": <base64 of H x W x 3 uint8>, "height", "width"}`, which skips
  the server's PNG decode: with PNG and rgb8 requests alternating on the p150a (2026-12-19, shared host), the server's
  request handling falls from about 34 to 7 ms and the client wall p50 from 120.3 to 103.2 ms (`fast`) and 127.0 to
  109.7 ms (`accurate`). `bench_served.py --image-format file,rgb8` measures both; the README has both rows.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`cosmos-h-dreams-p150`,
  `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150`, `totalsegmentator-p150` and `fast-foundationstereo-p150`)
  and no unpublished one.

## [0.2.2] - 2026-12-18

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub on 2026-12-18
  (`cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `rad-dino-p150`, `midnight-p150` and `totalsegmentator-p150`) and no
  unpublished one (those entries were 404 links).

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- NOTICE names the vendored tt-med-common (`code/tt_gr00t_h/_vendor/tt_med_common`).
- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.

### Changed

- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of GR00T-H-N1.7 on Tenstorrent p150a.
- TTNN port of GR00T-H-N1.7 (`nvidia/GR00T-H-N1.7`) for one Tenstorrent p150a, serving the `ucb_dvrk` embodiment, with `fast` and `accurate` profiles and a metal trace of the policy.
- fp32 CPU reference backend (`cpu_fp32`), host observation processor and action decoder.
- FastAPI server (`POST /predict`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the test PC, 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
