"""Manage TileLang's CUDA scheduling options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Edit these defaults to control CUDA compilation. Explicit pass_configs take
# precedence. None preserves the kernel's existing scheduling choice. Restart
# Python after editing this file so the module and compilation caches are fresh.
SCHEDULE_VALUES: dict[str, int | bool | str | None] = {
    # Software pipeline
    "num_stages": 6,  # Override T.Pipelined depth. 0 disables inferred pipelines.
    # Copy lowering and L2 cache hints
    "coalesced_width": 8,  # Width in elements.
    "prefer_instruction": "cp_async",  # "sync", "cp_async", or "tma"
    "disable_tma": False,
    "eviction_policy": "evict_first",  # "evict_normal", "evict_first", or "evict_last"
    # GEMM warp partitioning
    "gemm_warp_policy": 2,  # GemmWarpPolicy values 0 (Square), 1 (FullRow), 2 (FullCol)
    # Warp specialization
    "disable_warp_group_reg_alloc": True,
    # Automatic warp specialization, enabled by kernel.py or pass_configs using
    # tl.enable_auto_warp_specialization="role_based".
    "auto_ws_max_blocks_per_sm": 2,
    "auto_ws_auxiliary_registers": 40,  # Multiples of 8 in [24, 256].
    "auto_ws_cp_async_load_registers": 24,  # Multiples of 8 in [24, 256].
}

SCHEDULE_OPTIONS = {f"tl.{name}": name for name in SCHEDULE_VALUES}


def get_schedule_options(pass_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge managed defaults with explicit per-compilation scheduling options.

    Compilation applies these options before scheduling and layout inference.
    A None entry in pass_configs uses the managed default.
    Manual pipeline order/stage schedules are preserved. Explicit async-copy
    APIs retain their instruction contracts. Copy instruction preferences apply
    only to compatible global/shared memory directions. Disabling warp-group
    register allocation suppresses all set_max_nreg calls, including explicit calls.
    """
    cfg = pass_configs or {}
    options = {}
    for key, name in SCHEDULE_OPTIONS.items():
        value = cfg.get(key)
        if value is None:
            value = SCHEDULE_VALUES[name]
        if value is None:
            continue
        # PassContext represents both Bool and Integer values as IntImm.
        if getattr(value, "dtype", None) == "bool":
            value = bool(value)
        else:
            value = getattr(value, "value", value)
        options[key] = value
    return options
