# Changelog

All notable changes to gr00t-h-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-15

### Added

- First public release of GR00T-H-N1.7 on Tenstorrent p150a.
- TTNN port of GR00T-H-N1.7 (`nvidia/GR00T-H-N1.7`) for one Tenstorrent p150a, serving the `ucb_dvrk` embodiment, with `fast` and `accurate` profiles and a metal trace of the policy.
- fp32 CPU reference backend (`cpu_fp32`), host observation processor and action decoder.
- FastAPI server (`POST /predict`, `GET /health`, `GET /info`), Python API (`PYTHON.md`) and serving notes (`SERVING.md`).
- Speed evidence from the WAVEFIVE test PC, 2026-12-11, in `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md`.
- Validation method in `docs/VALIDATION.md`; accuracy validation results are not published yet.
