"""Recompile using the original TileLang/NVCC path and run the paired holdout."""

from functools import partial
import json
import random
from statistics import mean, stdev
from unittest.mock import patch
import os

from assemble import DIR, SEED, VERSION, digest, flags
from search import prepare, read, warm, gpu_status, time_batch, torch
from tilelang.contrib import nvcc
from tilelang.cuda.compile_options import ptxas
from examples.gemm.example_gemm import matmul

shape = dict(M=1024, N=1024, K=1024, block_M=128, block_N=128, block_K=32)


def full_compile(row):
    real_compile = nvcc.compile_cuda
    record = []

    def check(code, fmt, arch, options, verbose, **kwargs):
        assert fmt == "cubin" and "sm_89" in str(arch)
        assert code.strip() == (DIR / "gemm.cu").read_text().strip()
        assert [x.split("=", 1)[1] for x in options if x.startswith("--ptxas-options=")] == flags(row["config"])
        blob = real_compile(code, fmt, arch, options=options, verbose=verbose, **kwargs)
        record.append(digest(blob)[0])
        return blob

    with patch.dict(ptxas.PTXAS_VALUES, row["config"]), patch.object(nvcc, "compile_cuda", check):
        k = matmul.compile(**shape)
    print("full recompile", row["id"], record, row["sha"], flush=True)
    assert record == [row["sha"]], "Different machine code or cached binary"
    return k


def run_comparison(selected, final=False):
    assert nvcc.get_nvcc_version() == VERSION
    assert os.environ.get("TILELANG_DISABLE_CACHE") == "1"
    a, b, ref, flush = prepare()
    rows = list(selected.values())
    print("recompiling ids", list(selected), flush=True)
    kernels = [full_compile(d) for d in rows]
    runners = [partial(k, a, b) for k in kernels]
    x, y = torch.randint(-2, 3, (2, 1024, 1024), device="cuda").half()
    int_ref = (x.float() @ y.float()).half()
    existing = kernels[0](a, b)
    for k in kernels:
        result = k(a, b)
        torch.testing.assert_close(result, ref, rtol=0.01, atol=0.01)
        assert torch.equal(existing, result) and torch.equal(k(x, y), int_ref)
    rng = random.Random(SEED + (44 if final else 22))
    warm(runners[0], flush)
    warm(runners[0], flush)
    # First profile is untimed to initialize CUPTI.
    time_batch(runners, flush, 2, rng)
    phases = {}
    for repeat, label in [(1, "single"), (128, "confirmation")]:
        warm(runners[0], flush)
        before = gpu_status()
        samples = time_batch(runners, flush, repeat, rng)
        after = gpu_status()
        print(label, before, after, flush=True)
        stats = []
        for d, v in zip(rows, samples):
            rec = dict(
                id=d["id"],
                config=d["config"],
                sha=d["sha"],
                flags=d["flags"],
                registers=d["registers"],
                before=before,
                after=after,
                us=v,
                mean_us=mean(v),
                sd_us=stdev(v),
                relative=mean(v) / mean(samples[0]),
                repeat=repeat,
                correct=True,
            )
            print(d["id"], mean(v), stdev(v), v, flush=True)
            stats.append(rec)
        phases[label] = stats
    # Match the example's own timing API, with the same input tensors for each configuration.
    # Rotate execution order so clock changes affect candidates equally.
    fastest = min(range(2, len(rows)), key=lambda i: phases["confirmation"][i]["mean_us"])
    ids = list(range(len(rows))) if final else list(dict.fromkeys([0, 1, fastest, 2]))
    values = {i: [] for i in ids}
    profs = {i: kernels[i].get_profiler() for i in ids}
    before = gpu_status()
    for _ in range(5):
        rng.shuffle(ids)
        for i in ids:
            warm(runners[i], flush)
            us = 1e3 * profs[i].do_bench(backend="cupti", input_tensors=[a, b])
            values[i].append(us)
            print("example", rows[i]["id"], us, flush=True)
    after = gpu_status()
    phases["example"] = [
        dict(
            id=rows[i]["id"],
            config=rows[i]["config"],
            before=before,
            after=after,
            us=v,
            mean_us=mean(v),
            sd_us=stdev(v),
            relative=mean(v) / mean(values[0]),
        )
        for i, v in values.items()
    ]
    print("example means", [(d["id"], d["mean_us"], d["sd_us"]) for d in phases["example"]], flush=True)
    (DIR / ("comparison.json" if final else "verification.json")).write_text(json.dumps(phases, indent=2) + "\n")


if __name__ == "__main__":
    checked = read(DIR / "shortlist.jsonl")
    raw = [d for path in ["search", "refine", "coverage"] for d in read(DIR / (path + ".jsonl")) if not d["control"]]
    selected = {d["id"]: d for d in checked[:2] + sorted(checked, key=lambda d: d["mean_us"])[:4]}
    for key in ["relative", "mean_us"]:
        d = min(raw, key=lambda r: r[key])
        selected.setdefault(d["id"], d)
    run_comparison(selected)
