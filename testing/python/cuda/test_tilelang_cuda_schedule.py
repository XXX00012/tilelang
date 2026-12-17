"""CUDA scheduling defaults must affect lowering and preserve explicit APIs."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.cuda.compile_options.schedule import SCHEDULE_VALUES
from tilelang.testing.ir import collect_calls, collect_nodes

_TARGET = tvm.target.Target({"kind": "cuda", "arch": "sm_89"})


def _apply(func, config):
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    with tvm.transform.PassContext(config=config):
        return tilelang.cuda.transform.ApplyScheduleConfig()(mod)["main"]


def _loop_kernel(num_stages=0):
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=32):
            for k in T.Pipelined(4, num_stages=num_stages):
                A[k] += 1
            for j in T.serial(4):
                A[j] += 1

    return kernel


@pytest.mark.parametrize("local_stages,override,expected", [(0, 3, 3), (2, 3, 3), (2, 0, None), (2, None, 2)])
def test_num_stages_override(local_stages, override, expected):
    func = _loop_kernel(local_stages)
    config = {} if override is None else {"tl.num_stages": override}
    transformed = _apply(func, config)
    loops = {str(loop.loop_var.name): loop for loop in collect_nodes(transformed, tvm.tirx.For)}
    value = loops["k"].annotations.get("num_stages")
    assert (None if value is None else int(value)) == expected
    assert "num_stages" not in loops["j"].annotations
    assert all("tl.pipelined" not in loop.annotations for loop in loops.values())
    # Applying an override must leave the reusable input function unchanged.
    original = {str(loop.loop_var.name): loop for loop in collect_nodes(func, tvm.tirx.For)}
    assert int(original["k"].annotations.get("num_stages", 0)) == local_stages


def test_manual_pipeline_is_preserved():
    @T.prim_func
    def kernel(A: T.Tensor((4,), T.float32)):
        with T.Kernel(1, threads=32):
            for k in T.Pipelined(4, order=[0], stage=[0]):
                A[k] += 1

    transformed = _apply(kernel, {"tl.num_stages": 3})
    (loop,) = [loop for loop in collect_nodes(transformed, tvm.tirx.For) if str(loop.loop_var.name) == "k"]
    assert "num_stages" not in loop.annotations
    assert list(map(int, loop.annotations["tl_pipeline_order"])) == [0]
    assert list(map(int, loop.annotations["tl_pipeline_stage"])) == [0]


def _copy_kernel():
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            F = T.alloc_fragment((128,), T.float32)
            T.copy(A, S, prefer_instruction="sync", coalesced_width=1)
            T.copy(S, F)
            T.copy(F, B)
            T.copy(S, B)
            T.async_copy(A, S)
            T.ptx_wait_group(0)
            barrier = T.alloc_barrier([32])
            T.tma_copy(A, S, barrier=barrier)

    return kernel


@pytest.mark.parametrize("instruction,expected_indices", [("sync", [0, 3]), ("cp_async", [0]), ("tma", [0, 3])])
def test_copy_schedule_override(instruction, expected_indices):
    func = _apply(
        _copy_kernel(),
        {
            "tl.coalesced_width": 2,
            "tl.prefer_instruction": instruction,
            "tl.disable_tma": False,
            "tl.eviction_policy": "evict_last",
        },
    )
    calls = collect_calls(func, op="tl.tileop.copy")
    assert len(calls) == 4
    for index, call in enumerate(calls):
        assert int(call.annotations["coalesced_width"]) == 2
        assert int(call.annotations["eviction_policy"]) == 2
        assert not bool(call.annotations["disable_tma"])
        if index in expected_indices:
            assert call.annotations["prefer_instruction"].value == instruction
        else:
            assert "prefer_instruction" not in call.annotations
    (explicit_async,) = collect_calls(func, op="tl.tileop.async_copy")
    assert "prefer_instruction" not in explicit_async.annotations
    assert "disable_tma" not in explicit_async.annotations
    (explicit_tma,) = collect_calls(func, op="tl.tileop.tma_copy")
    assert "prefer_instruction" not in explicit_tma.annotations
    assert "disable_tma" not in explicit_tma.annotations


def test_parallel_coalesced_width():
    @T.prim_func
    def kernel(A: T.Tensor((32, 32), T.float32)):
        with T.Kernel(1, threads=32):
            for i, j in T.Parallel(32, 32, coalesced_width=1):
                A[i, j] += 1

    func = _apply(kernel, {"tl.coalesced_width": 4})
    loops = {str(loop.loop_var.name): loop for loop in collect_nodes(func, tvm.tirx.For)}
    assert int(loops["i"].annotations["coalesced_width"]) == 4
    assert "coalesced_width" not in loops["j"].annotations


def test_gemm_warp_policy():
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), T.float16), B: T.Tensor((64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            U = T.alloc_shared((64, 64), T.float16)
            C = T.alloc_fragment((64, 64), T.float32)
            T.copy(A, S)
            T.copy(B, U)
            T.gemm(S, U, C, policy=T.GemmWarpPolicy.FullRow, clear_accum=True)

    transformed = _apply(kernel, {"tl.gemm_warp_policy": 2})
    (call,) = collect_calls(transformed, op="tl.tileop.gemm")
    assert int(call.args[8]) == 2
    (original,) = collect_calls(kernel, op="tl.tileop.gemm")
    assert int(original.args[8]) == 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("tl.num_stages", -1),
        ("tl.coalesced_width", 0),
        ("tl.gemm_warp_policy", 3),
        ("tl.prefer_instruction", "invalid"),
        ("tl.eviction_policy", "invalid"),
    ],
)
def test_invalid_schedule_config(key, value):
    with pytest.raises(tvm.error.InternalError, match=key):
        _apply(_loop_kernel(), {key: value})


def test_managed_default_changes_public_lowering(monkeypatch):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            T.copy(A, S)
            T.copy(S, B)

    monkeypatch.setitem(SCHEDULE_VALUES, "prefer_instruction", "sync")
    sync_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    monkeypatch.setitem(SCHEDULE_VALUES, "prefer_instruction", "cp_async")
    async_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert "cp_async_gs" not in sync_source
    assert "cp_async_gs" in async_source
    with tvm.transform.PassContext(config={"tl.prefer_instruction": "sync"}):
        explicit_source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert explicit_source == sync_source


def test_managed_tma_defaults_change_public_lowering(monkeypatch):
    @T.prim_func
    def kernel(A: T.Tensor((64, 64), T.float16), B: T.Tensor((64, 64), T.float16)):
        with T.Kernel(1, threads=128):
            S = T.alloc_shared((64, 64), T.float16)
            T.copy(A, S)
            T.copy(S, B)

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_90"})
    monkeypatch.setitem(SCHEDULE_VALUES, "disable_tma", False)
    monkeypatch.setitem(SCHEDULE_VALUES, "eviction_policy", "evict_last")
    with tvm.transform.PassContext(config={"tl.disable_warp_specialized": True}):
        enabled = tilelang.lower(kernel, target=target).kernel_source
        monkeypatch.setitem(SCHEDULE_VALUES, "disable_tma", True)
        disabled = tilelang.lower(kernel, target=target).kernel_source
    assert "tl::tma_store<tl::CacheHintSm90::EVICT_LAST>" in enabled
    assert "tl::tma_store" not in disabled


def test_sync_default_preserves_explicit_async_codegen(monkeypatch):
    @T.prim_func
    def kernel(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=32):
            S = T.alloc_shared((128,), T.float32)
            U = T.alloc_shared((128,), T.float32)
            T.copy(A, S)
            T.async_copy(A, U)
            T.ptx_wait_group(0)
            for i in T.Parallel(128):
                B[i] = S[i] + U[i]

    monkeypatch.setitem(SCHEDULE_VALUES, "prefer_instruction", "sync")
    source = tilelang.lower(kernel, target=_TARGET).kernel_source
    assert source.count("tl::cp_async_gs<") == 1
    assert "cp_async_wait<0>" in source
