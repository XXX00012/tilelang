"""Benchmark TileLang's GEMM on one GPU, recording only CUPTI kernel activities."""

import ctypes
from statistics import mean, stdev
import json
import os
import random
import subprocess

import torch
from cuda.bindings import driver as cu
from assemble import DIR, SEED, assemble
from tilelang.profiler.torch_bench import _flush_cache


def success(result):
    status, *other = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(result)
    return other[0] if other else None


def gpu_status():
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.startswith("GPU-") and "," not in gpu
    status = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    others = [x for x in status.split() if int(x) != os.getpid()]
    if others:
        raise RuntimeError(f"Other compute jobs on selected GPU {others}")
    return subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--format=csv,noheader,nounits",
            "--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used",
        ],
        text=True,
    ).strip()


def profile(seq, flush):
    # Each activity is one GEMM. Ignore the warmup and reduction kernels.
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for run in seq:
            flush()
            run()
        torch.cuda.synchronize()
    times = [
        e.self_device_time_total for e in prof.events() if e.device_type.name == "CUDA" and e.name == "matmul_kernel"
    ]
    assert len(times) == len(seq) and min(times) > 0, (len(times), len(seq))
    return times


def prepare():
    print("GPU", gpu_status(), flush=True)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 9)
    print(torch.cuda.get_device_properties(0), flush=True)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    a, b = torch.randn((2, 1024, 1024), device="cuda").half()
    ref = (a.float() @ b.float()).half()
    cache = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")

    def flush():
        _flush_cache(cache)

    return a, b, ref, flush


class Variant:
    def __init__(self, info, a, b, compiled=None):
        meta, blob = compiled or assemble(info["config"])
        assert meta["sha"] == info["sha"]
        self.mod = success(cu.cuModuleLoadData(blob))
        self.fn = success(cu.cuModuleGetFunction(self.mod, b"matmul_kernel"))
        self.out = torch.full_like(a, float("nan"))
        self.params = (ctypes.c_void_p * 3)(a.data_ptr(), b.data_ptr(), self.out.data_ptr())
        self.args = (ctypes.c_void_p * 3)(*(ctypes.addressof(self.params) + i * 8 for i in range(3)))
        self.ptr = ctypes.addressof(self.args)
        self.stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        self()

    def __call__(self):
        success(cu.cuLaunchKernel(self.fn, 8, 8, 1, 128, 1, 1, 49152, self.stream, self.ptr, 0))

    def close(self):
        success(cu.cuModuleUnload(self.mod))


def time_batch(runners, flush, repeat, rng):
    starts = list(range(len(runners)))
    # Five interleaved rounds. Each round is a mean over 'repeat' individual launches.
    order = []
    for _ in range(5):
        rng.shuffle(starts)
        order.extend(starts)
    for _ in range(32):
        flush()
        runners[0]()
    for run in runners:
        flush()
        run()
    seq = [runners[i] for i in order for _ in range(repeat)]
    times = profile(seq, flush)
    results = [[] for _ in runners]
    for k, i in enumerate(order):
        results[i].append(mean(times[k * repeat : (k + 1) * repeat]))
    assert all(len(row) == 5 for row in results)
    return results


if __name__ == "__main__":
    a, b, ref, flush = prepare()
    rows = [json.loads(s) for s in (DIR / "catalog.jsonl").read_text().splitlines()[:2]]
    runners = [Variant(row, a, b) for row in rows]
    for run in runners:
        torch.testing.assert_close(run.out, ref, rtol=0.01, atol=0.01)
        assert torch.equal(run.out, runners[0].out)
    rng = random.Random(SEED)
    for n in [1, 1, 8, 32, 128, 64]:
        res = time_batch(runners, flush, n, rng)
        print("round length", n, [(v, mean(v), stdev(v)) for v in res], gpu_status(), flush=True)
    for run in runners:
        run.close()
