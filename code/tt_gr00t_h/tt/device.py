"""Open the p150 as a 1x1 mesh (tt_dit's Qwen3-VL modules take a MeshDevice). Worker dispatch cores by default:
stock tt-metal 18b718f8 does not open a p150 with ETH dispatch. TT_DISPATCH_CORE_TYPE=eth|worker overrides."""

from __future__ import annotations

import contextlib
import os


def resolve_dispatch() -> str:
    mode = os.environ.get("TT_DISPATCH_CORE_TYPE") or ("eth" if os.environ.get("TT_METAL_SIMULATOR") else "worker")
    if mode not in ("eth", "worker"):
        raise ValueError(f"TT_DISPATCH_CORE_TYPE={mode!r}: expected eth or worker")
    return mode


@contextlib.contextmanager
def open_p150(trace_region_size: int = 0):
    import ttnn

    core = ttnn.DispatchCoreType.ETH if resolve_dispatch() == "eth" else ttnn.DispatchCoreType.WORKER
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=trace_region_size,
                                 dispatch_core_config=ttnn.DispatchCoreConfig(core))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)
