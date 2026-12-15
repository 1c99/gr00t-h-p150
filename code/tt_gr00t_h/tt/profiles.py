"""Precision profiles, one table. The device code reads every precision knob from here.

  accurate  bf16 weights; action-head matmuls, LayerNorms and SDPA at HiFi4 with fp32 accumulation; backbone
            linears at HiFi4 (tt_dit `high_fidelity_linears`, plus the vision patch embedding).
  fast      bfloat8_b action-head matmul weights, HiFi2 matmuls; backbone linears at tt_dit's default HiFi2.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    fidelity: str
    fp32_acc: bool
    approx: bool = False


HIFI4_FP32 = Kernel("HiFi4", True)
HIFI2_FP32 = Kernel("HiFi2", True)


@dataclass(frozen=True)
class Profile:
    name: str
    weights: str  # default ttnn dtype name of action-head matmul weights
    matmul: Kernel
    layernorm: Kernel
    sdpa: Kernel
    backbone_hifi4: bool
    overrides: tuple[tuple[str, str], ...] = ()

    def weight_dtype(self, group: str):
        import ttnn

        return getattr(ttnn, dict(self.overrides).get(group, self.weights))


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", "bfloat16", HIFI4_FP32, HIFI4_FP32, HIFI4_FP32, backbone_hifi4=True),
    "fast": Profile("fast", "bfloat8_b", HIFI2_FP32, HIFI4_FP32, HIFI4_FP32, backbone_hifi4=False),
}


def kernel_config(k: Kernel):
    import ttnn

    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, k.fidelity),
                                            math_approx_mode=k.approx, fp32_dest_acc_en=k.fp32_acc,
                                            packer_l1_acc=True)
