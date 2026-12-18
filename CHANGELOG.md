# Changelog

All notable changes to gr00t-h-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-18

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the WAVEFIVE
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
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the WAVEFIVE
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the WAVEFIVE p150a: every row with its numbers in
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
- Speed evidence from the WAVEFIVE test PC, 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
