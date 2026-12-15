"""The canonical camera pixels: the host resize must run on x86 ATen kernels whose uint8 antialiased resize is the
fixed-point one (AVX2, AVX512), and those kernels must give the same pixels."""
import json
import os
import platform
import subprocess
import sys

import pytest
import torch

from tt_gr00t_h.host.processor import CANONICAL_X86_KERNELS, check_cpu_kernels


@pytest.mark.parametrize("capability", CANONICAL_X86_KERNELS)
def test_x86_canonical_kernels_pass(capability):
    check_cpu_kernels("x86_64", capability)


@pytest.mark.parametrize("machine", ["x86_64", "AMD64"])
def test_x86_scalar_kernels_refused(machine):
    with pytest.raises(RuntimeError, match="ATEN_CPU_CAPABILITY"):
        check_cpu_kernels(machine, "DEFAULT")


def test_non_x86_hosts_not_checked():
    check_cpu_kernels("arm64", "DEFAULT")


RESIZE = """
import hashlib, json, torch
from tt_gr00t_h.host.processor import resize_with_padding
g = torch.Generator().manual_seed(0)
out = {}
for h, w in [(960, 1280), (480, 640), (720, 1280), (1080, 1920), (257, 411), (300, 300), (1000, 333)]:
    img = torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8)
    out[f"{h}x{w}"] = hashlib.sha256(resize_with_padding(img, (256, 256)).numpy().tobytes()).hexdigest()
print(json.dumps({"capability": torch.backends.cpu.get_cpu_capability(), "sha256": out}))
"""


def _resize_digests(capability: str) -> dict:
    env = {**os.environ, "ATEN_CPU_CAPABILITY": capability}
    run = subprocess.run([sys.executable, "-c", RESIZE], env=env, capture_output=True, text=True, check=True)
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64") or torch.backends.cpu.get_cpu_capability() != "AVX512",
                    reason="needs an x86 host with AVX-512 to run both canonical kernels")
def test_avx2_and_avx512_resize_give_the_same_pixels():
    a, b = _resize_digests("avx2"), _resize_digests("avx512")
    assert (a["capability"], b["capability"]) == ("AVX2", "AVX512")
    assert a["sha256"] == b["sha256"]
