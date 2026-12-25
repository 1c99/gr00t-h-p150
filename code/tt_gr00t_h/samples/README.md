# Samples

> **Release v0.2.** The sample's fp32 reference file described here ships from v0.2.4. It is one example output, not
> an accuracy result: accuracy check v2 results are in `docs/ACCURACY.md`.


One observation of the UCB dVRK debridement task and what the fp32 CPU reference returns for it. The server smoke
test, `examples/quickstart.py` and the host tests read it.

| file | content | sha256 |
|---|---|---|
| `ucb_565_00060.png` | left endoscope frame, 1280 x 960 RGB, unchanged | `1f0231a26c0824726048d3eb9af9eb7c65ff17defcdb385a9b92bcd543550dc3` |
| `ucb_565_00060.json` | the robot state of that frame (joint angles, gripper jaws, PSM poses as xyz + quaternion xyzw), the task instruction, seed 0, and the source | `592b9885c63fa515e1a7df9728702d4edb3dc3b3fa1a33d57be6cfc360d4d653` |
| `ucb_565_00060.reference.json` | the `cpu_fp32` backend's 50-step action chunk for seed 0 (absolute actions per group, and the 20 used columns of the normalised chunk) | `c4c6d59825d9fe4e600e05956c7d08d1976ea2f8602033b79069346074fa912c` |

Source: `nvidia/PhysicalAI-Robotics-Open-H-Embodiment` at revision `e29dda7cabf2a2626634c7822db27695553ae523`,
subset `Surgical/ucberkeley/debridement_lerobot`, test-split episode 565, frame 60, video
`observation.images.left`. Dataset: "DVRK Surgical Debridement Dataset", Kush Hari, Ziyang Chen, Ria Jain, Preethi
Satish, Sareena Mann and Ken Goldberg (UC Berkeley, 2025), published in Open-H-Embodiment. Licence: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The frame was decoded from the episode's
H.264 video and saved as PNG; no pixel was changed. The stereo right frame is not shipped: the checkpoint's
`ucb_dvrk` configuration feeds the left camera only.

`code/scripts/make_sample_refs.py` cut the frame and wrote the reference (transformers 5.12.1, torch 2.11.0 CPU,
GR00T-H-N1.7 at `04938f866d67568a28a7ea429216b325768ba834`).

Research use only. The actions are not for controlling a robot on a patient.
