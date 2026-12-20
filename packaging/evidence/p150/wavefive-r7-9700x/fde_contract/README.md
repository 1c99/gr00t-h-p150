# TT-Robotics contract and raw frames (WAVEFIVE p150a, 2026-12-19)

Every run under the card lock, traced server (`GR00T_H_TRACE=1`), `ucb_dvrk`, the shipped sample with seed 0. Niced
CPU jobs of other sessions ran beside these runs (load average about 9 on 16 threads; `run_*.log`).

- `served/served.paired.{fast,accurate}.jsonl`: `code/scripts/bench_served.py --n 50 --image-format file,rgb8`, PNG
  and rgb8 requests alternating one by one against one server, one row per format. The card's rgb8 row and the
  before/after comparison come from these.
- `served/served.head.*.jsonl` (the code before the change, PNG) and `served/served.new.*.jsonl` (after, PNG then
  rgb8, not interleaved): the first, unpaired runs of the same day, kept on record.
- `served/smoke.*.json`: the server smoke test of the paired runs (PASS, both profiles).
- `ttr/`: TT-Robotics 2.1.0b2 (`tt-robotics spec|check|bench --json`, its first line is the CLI's progress line).
  `check.head.*`: FAIL on `info.inputs`, nothing sent. `check.new.*`: PASS, the `/demo` request answered with PCC
  0.999972 (`fast`) and 0.999988 (`accurate`) against the fp32 CPU chunk. `ttr_bench.new.*`: 50 requests, with the
  device time read from `timing_ms.device`.
