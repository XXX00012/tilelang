"""CUPTI-only categorical Bayesian search for examples/gemm/example_gemm.py."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import tilelang
from examples.gemm.example_gemm import matmul
from tilelang.contrib import nvcc
from tilelang.cuda.compile_options import kernel, layout, ptxas, schedule, tir

AUTO = dict(selection="auto", default_candidate=0, choices={}, dump_dir=None)
GEMM = dict(M=1024, N=1024, K=1024, block_M=128, block_N=128, block_K=32)
SEED = 20261218
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/gemm_layout_rerun").resolve()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def append(name, data):
    with (OUT / name).open("a") as dest:
        print(json.dumps(data), file=dest)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def gpu_status():
    return command(
        "nvidia-smi",
        "-i",
        os.environ["CUDA_VISIBLE_DEVICES"],
        "--query-gpu=index,uuid,name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu",
        "--format=csv",
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manual(candidate):
    return dict(AUTO, selection="manual", choices={0: int(candidate)})


def build(config):
    # Record the actual NVCC output passed to the runtime, without recompiling it.
    binaries = []
    compile_cuda = nvcc.compile_cuda

    def capture(*args, **kwargs):
        binary = compile_cuda(*args, **kwargs)
        binaries.append(bytes(binary))
        return binary

    layout.LAYOUT_VALUES.update(config)
    try:
        with patch.object(nvcc, "compile_cuda", capture):
            compiled = matmul.compile(**GEMM)
        assert compiled.pass_configs == layout.get_layout_options(), compiled.pass_configs
    finally:
        layout.LAYOUT_VALUES.update(AUTO)
    assert len(binaries) == 1, "Use run.sh with NVCC and caches disabled"
    code = compiled.get_kernel_source().encode()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.cubin"
        path.write_bytes(binaries[0])
        sass = command("cuobjdump", "--dump-sass", str(path))
    hashes = dict(cuda_sha256=digest(code), sass_sha256=digest(sass.encode()))
    return compiled, hashes


def trace(config):
    with tempfile.TemporaryDirectory() as tmp:
        _, hashes = build(dict(config, dump_dir=tmp))
        (path,) = Path(tmp).glob("*/manifest.json")
        manifest = json.loads(path.read_text())
        assert manifest["status"] == "success"
        snapshots = {}
        for row in manifest["components"][0]["candidates"]:
            if row["status"] == "success":
                record = json.loads((path.parent / row["file"]).read_text())
                snapshot = {key: record[key] for key in ("buffers", "loops")}
                signature = digest(json.dumps(snapshot, sort_keys=True).encode())
                row["layout_sha256"] = signature
                snapshots[signature] = snapshot
        if config["selection"] == "auto":
            save("layouts.json", snapshots)
            for component in manifest["components"]:
                for row in component["candidates"]:
                    row.pop("file")
            save("candidates.json", manifest)
        selected = [c["selected_candidate"] for c in manifest["components"]]
        return manifest, selected, hashes


def setup():
    OUT.mkdir(parents=True, exist_ok=False)
    assert torch.cuda.device_count() == 1
    assert layout.LAYOUT_VALUES == AUTO
    defaults = dict(ptxas=ptxas.PTXAS_VALUES, kernel=kernel.KERNEL_VALUES, tir=tir.TIR_VALUES, schedule=schedule.SCHEDULE_VALUES)
    assert all(v is None for options in defaults.values() for v in options.values())
    files = [
        "examples/gemm/example_gemm.py",
        "tilelang/cuda/compile_options/layout.py",
        "src/transform/layout_inference/layout_inference.cc",
        "build/lib/libtilelang.so",
    ]
    save(
        "metadata.json",
        dict(
            date=datetime.now().astimezone().isoformat(),
            git_commit=command("git", "rev-parse", "HEAD"),
            sha256={f: digest(Path(f).read_bytes()) for f in files},
            gpu=gpu_status(),
            python=platform.python_version(),
            torch=torch.__version__,
            tilelang=tilelang.__version__,
            nvcc=command("nvcc", "--version"),
            cuda_home=os.environ["CUDA_HOME"],
            torch_cuda=torch.version.cuda,
            gemm=GEMM,
            seed=SEED,
            compiler_overrides=defaults,
            metric="CUPTI kernel runtime in ms",
            tilelang_cache=False,
        ),
    )
    save("baseline_config.json", AUTO)
    torch.manual_seed(SEED)
    inputs = [torch.randn(1024, 1024).cuda().half() for _ in range(2)]
    auto, auto_hashes = build(AUTO)
    reference = auto(*inputs)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.testing.assert_close(reference, (inputs[0].float() @ inputs[1].float()).half(), atol=0.03125, rtol=0.001)
    manifest, selected, trace_hashes = trace(AUTO)
    assert auto_hashes == trace_hashes
    assert manifest["pass_configs"] == {}
    assert selected == [0] * 7
    rows = manifest["components"]
    assert all([r["id"] for r in c["candidates"]] == [0] for c in rows[1:])
    ids = [r["id"] for r in rows[0]["candidates"] if r["status"] == "success"]
    assert ids == list(range(5))
    profiles = {"auto": auto.get_profiler()}
    builds = {"auto": dict(config=AUTO, selected=selected, **auto_hashes)}
    for idx in ids:
        cfg = manual(idx)
        raw, selected, hashes = trace(cfg)
        assert raw["cost_model"] is None and selected == [idx] + [0] * 6
        assert raw["components"][0]["candidates"][idx]["layout_sha256"] == rows[0]["candidates"][idx]["layout_sha256"]
        compiled, info = build(cfg)
        assert info == hashes
        assert torch.equal(compiled(*inputs), reference), idx
        profiles[idx] = compiled.get_profiler()
        builds[idx] = dict(config=cfg, selected=selected, output_equal_to_auto=True, **info)
        print("verified", idx, info, flush=True)
        save("builds.json", builds)
    return ids, inputs, profiles, builds


def timed(profile, inputs):
    ms = float(profile.do_bench(backend="cupti", input_tensors=inputs))
    if not np.isfinite(ms) or ms <= 0:
        raise ValueError(f"Invalid CUPTI measurement {ms}")
    return ms


def gp_posterior(history, center):
    # GP on log latency with k(i,j)=0.10^2 * 1[i==j]. Candidate IDs are unordered.
    # Repeated observations of each category have an analytic normal posterior.
    count = np.array([len(group) for group in history])
    totals = np.array([np.log(group).sum() for group in history])
    variance = 1 / (1 / 0.10**2 + count / 0.025**2)
    mean = variance * (np.log(center) / 0.10**2 + totals / 0.025**2)
    return mean, np.sqrt(variance)


def optimize(ids, inputs, profiles):
    rng = np.random.default_rng(SEED)
    warm = [timed(profiles["auto"], inputs) for _ in range(7)]
    center = median(warm)
    print("Pre-search baseline (ms)", warm)
    history = [[] for _ in ids]
    seeds = list(rng.permutation(ids))
    for step in range(len(ids) + 25):
        mean, std = gp_posterior(history, center)
        lcb = mean - 2.0 * std
        seed = step < len(ids)
        idx = int(seeds[step] if seed else np.argmin(lcb))
        samples = [timed(profiles[idx], inputs) for _ in range(3)]
        history[idx].append(median(samples))
        record = dict(
            iteration=step,
            stage="seed" if seed else "GP-LCB",
            candidate=idx,
            config=manual(idx),
            samples_ms=samples,
            median_ms=median(samples),
            prior_to_trial_lcb_ms=np.exp(lcb).tolist(),
        )
        append("trials.jsonl", record)
        print(step, record["stage"], idx, record["median_ms"])
    mean, std = gp_posterior(history, center)
    best = int(np.argmin(mean))
    summary = [
        dict(
            candidate=i,
            trials=len(history[i]),
            median_of_trials_ms=median(history[i]),
            posterior_median_ms=float(np.exp(mean[i])),
            posterior_log_std=float(std[i]),
        )
        for i in ids
    ]
    save("best_config.json", manual(best))
    save("search.json", dict(baseline_warm_ms=warm, best_candidate=best, candidates=summary))
    print("Best posterior log-runtime", best)
    return best


def confirm(best, inputs, profiles, builds):
    # Fresh, balanced and interleaved pairs, independent of the search observations.
    rng = np.random.default_rng(SEED + 1)
    pairs = []
    for step, flip in enumerate(rng.permutation([False, True] * 15)):
        order = [best, "auto"] if flip else ["auto", best]
        times = {key: timed(profiles[key], inputs) for key in order}
        row = dict(pair=step, order=order, auto_ms=times["auto"], manual_ms=times[best])
        append("confirmation.jsonl", row)
        print("pair", step, times)
        pairs.append([row["auto_ms"], row["manual_ms"]])
    data = np.array(pairs)
    auto, manual_ms = np.median(data, axis=0)
    # Resample complete pairs, keeping each pair's local GPU conditions together.
    draws = data[rng.integers(len(data), size=(20000, len(data)))]
    a, b = np.median(draws, axis=1).T
    lower, upper = np.percentile(100 * (1 - b / a), [2.5, 97.5])
    result = dict(
        best_candidate=best,
        best_config=manual(best),
        baseline_config=AUTO,
        manual_combinations=len(builds) - 1,
        unique_cuda_sources=len({row["cuda_sha256"] for row in builds.values()}),
        unique_sass=len({row["sass_sha256"] for row in builds.values()}),
        confirmation_pairs=len(data),
        baseline_median_ms=auto,
        best_manual_median_ms=manual_ms,
        speedup=auto / manual_ms,
        latency_reduction_percent=100 * (1 - manual_ms / auto),
        latency_reduction_bootstrap95_percent=[lower, upper],
        gpu_after=gpu_status(),
    )
    save("result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ids, inputs, profiles, builds = setup()
    best = optimize(ids, inputs, profiles)
    confirm(best, inputs, profiles, builds)
