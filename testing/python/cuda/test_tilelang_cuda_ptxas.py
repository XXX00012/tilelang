"""PTXAS configuration and forwarding, without invoking a CUDA compiler."""

import pytest

import tilelang.testing
from tilelang import PassConfigKey as Key
from tilelang.cuda.compile_options import get_cuda_compile_flags, ptxas


@tilelang.testing.requires_cuda(support_required="compile-only")
def test_ptxas_pass_context_overrides():
    config = {
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 0,
        Key.TL_PTXAS_ALLOW_EXPENSIVE_OPTIMIZATIONS: False,
        Key.TL_PTXAS_DEF_LOAD_CACHE: "cg",
        Key.TL_PTXAS_DEF_STORE_CACHE: "cs",
        Key.TL_PTXAS_FORCE_LOAD_CACHE: "ca",
        Key.TL_PTXAS_FORCE_STORE_CACHE: "wb",
        Key.TL_PTXAS_OPT_LEVEL: 0,
        Key.TL_PTXAS_MAXRREGCOUNT: 64,
    }
    with tilelang.transform.PassContext(config=config) as context, pytest.warns(UserWarning, match="can override"):
        flags = get_cuda_compile_flags(context.config, cuda_version=(12, 6))
    assert flags == [
        "--ptxas-options=--register-usage-level=0",
        "--ptxas-options=--allow-expensive-optimizations=false",
        "--ptxas-options=--def-load-cache=cg",
        "--ptxas-options=--def-store-cache=cs",
        "--ptxas-options=--force-load-cache=ca",
        "--ptxas-options=--force-store-cache=wb",
        "--ptxas-options=--opt-level=0",
        "--ptxas-options=--override-directive-values",
        "--ptxas-options=--maxrregcount=64",
    ]


def test_explicit_ptxas_flags_override_defaults_and_pass_configs(monkeypatch):
    monkeypatch.setattr(ptxas, "PTXAS_VALUES", dict.fromkeys(ptxas.PTXAS_VALUES))
    ptxas.PTXAS_VALUES["opt-level"] = 3
    config = {
        Key.TL_DEVICE_COMPILE_FLAGS: ["--ptxas-options=--register-usage-level=2"],
        Key.TL_PTXAS_REGISTER_USAGE_LEVEL: 5,
    }
    with pytest.warns(UserWarning, match="take precedence"):
        flags = get_cuda_compile_flags(config, cuda_version=(13, 0), compile_flags=["-Xptxas", "-O1"])
    assert flags == ["--ptxas-options=--register-usage-level=2", "-Xptxas", "-O1"]
