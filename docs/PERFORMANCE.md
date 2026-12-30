# Performance

Every number below was measured on the platform below, batch 1, the shipped sample with seed 0: on 2026-12-11,
except the [PNG and rgb8 rows](#served-png-and-raw-rgb8-frames-2026-12-19) of 2026-12-19. The 2026-12-11 numbers are
read from the JSON-lines files in [`packaging/evidence/p150/wavefive-r7-9700x/speed/`](../packaging/evidence/p150/wavefive-r7-9700x/speed/).

One p150a in the test PC: AMD Ryzen 7 9700X, ASRock B850M, 64 GB DDR5, p150a at PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`, fast dispatch with worker dispatch cores, 11 x 10 compute grid, 1 command queue.

## How the rows are measured

`code/scripts/bench.py` and `code/scripts/bench_served.py` measure every row. Rows are warm: p50 and p90 over N
calls after 3 warm-up calls. The card lock was held for each run. Trace replay equals the eager graph bit for bit
on all seven sample observations in both profiles (the `bitwise` record of each file).

| path | mode | fast p50 / p90 ms | accurate p50 / p90 ms | N |
| --- | --- | ---: | ---: | ---: |
| Device trace replay: inputs already in the trace buffers | trace | 65.5 / 65.6 | 68.8 / 68.8 | 50 |
| Traced call: upload the 4 inputs, trace replay, read the 50 x 132 action chunk back | trace | 66.7 / 67.2 | 69.9 / 70.3 | 50 |
| Device eager graph, inputs already on the device | eager | 71.8 / 72.0 | 74.1 / 74.2 | 50 |
| Python `Gr00tH(frames, state, instruction)`: preprocess + model + action decode | trace | 70.0 / 70.4 | 72.7 / 73.0 | 50 |
| Served `POST /predict`, trace on, HTTP client wall (base64 PNG frame in JSON) | served, trace | 99.1 / 99.4 | 102.3 / 103.2 | 50 |

Eager graph split by part, synchronised after each part (p50 ms, N = 50):

| part | fast | accurate |
| --- | ---: | ---: |
| vision tower | 10.0 | 11.3 |
| 16 text layers | 14.5 | 14.8 |
| VL LayerNorm, cross-attention K/V | 3.2 | 3.2 |
| 4 diffusion steps (32 blocks each) | 45.5 | 47.6 |

Sources: `speed/p150_fast.jsonl`, `speed/p150_accurate.jsonl`, `speed/p150_served_fast.jsonl`, `speed/p150_served_accurate.jsonl`, all dated 2026-12-11.

## Served PNG and raw rgb8 frames (2026-12-19)

One traced server per profile, with the raw `rgb8` input that 0.2.3 added; `bench_served.py --n 50 --image-format
file,rgb8` sends PNG and rgb8 requests alternating one by one. The host was shared: niced CPU jobs ran beside the
runs (load average about 9 on 16 threads). Compare PNG with rgb8 inside this table, not with the 2026-12-11 served row.

| path | mode | fast p50 / p90 ms | accurate p50 / p90 ms | N |
| --- | --- | ---: | ---: | ---: |
| Served `POST /predict`, base64 PNG frame, client wall | served, trace | 120.3 / 126.3 | 127.0 / 146.6 | 50 |
| Served `POST /predict`, raw `rgb8` frame, client wall | served, trace | 103.2 / 118.8 | 109.7 / 131.9 | 50 |

The server's own request handling before the model call (`server_p50_ms.request`) is 33.4 ms (`fast`) and 36.6 ms
(`accurate`) for PNG, and 6.5 ms and 6.6 ms for rgb8. Sources:
[`served.paired.fast.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/fde_contract/served/served.paired.fast.jsonl),
[`served.paired.accurate.jsonl`](../packaging/evidence/p150/wavefive-r7-9700x/fde_contract/served/served.paired.accurate.jsonl).

## Reading the table

- One action chunk covers 50 steps at 30 Hz (1.67 s of motion) and takes about 69 ms on the device.
- The fast profile halves the action head's weight bytes but saves only 3.2 ms of replay, so the diffusion steps
  are not bound by weight reads. Per-op launch cost and small-row matmuls (64 rows) are the likely limit. That is a
  guess: no device profile has tested it yet.
- In the served path, decoding the 1.4 MB PNG and the JSON takes about 23 ms of the server's time before the model
  call (`server_p50_ms` in the served files).

## Precision profiles

`accurate` is the default of the Python API, the server and the card. `fast` stores the action head's weights in
half the bytes of `accurate`. The patch embedding of the vision tower runs at HiFi4 in `accurate`. Per-module
settings are in `code/tt_gr00t_h/tt/` and the card (`tt-model.yaml`).
