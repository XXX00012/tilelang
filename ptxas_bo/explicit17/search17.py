"""Bayesian search restricted to PTXAS configurations with all 17 values set."""

from concurrent.futures import ThreadPoolExecutor
import json
import random
from statistics import mean, stdev

import numpy as np

from assemble import BASE, DIR, SEED, assemble
from measure import Variant, gpu_status, prepare, time_batch, torch
from search import acquire, features, read, warm


def load_candidates():
    rows = read(DIR / "pool.jsonl")
    unique = {}
    for row in rows:
        if "sha" not in row:
            continue
        assert len(row["config"]) == 17 and all(v is not None for v in row["config"].values())
        unique.setdefault(row["sha"], row)
    pool = list(unique.values())
    assert len(pool) > 32
    return pool


def initial_design(pool, size, rng):
    selected = []
    seen_modes = set()
    for i, row in enumerate(pool):
        c = row["config"]
        mode = (c["opt-level"], c["Ofast-compile"], c["allow-expensive-optimizations"])
        if mode not in seen_modes:
            selected.append(i)
            seen_modes.add(mode)
    if len(selected) < size:
        remain = [i for i in range(len(pool)) if i not in set(selected)]
        selected.extend(rng.sample(remain, size - len(selected)))
    return selected[:size]


def run(batch_size=32, batches=16):
    rng = random.Random(SEED + 1700)
    pool = load_candidates()
    X = np.asarray([features(row) for row in pool], dtype=float)
    chosen = initial_design(pool, batch_size, rng)
    measured = []
    a, b, ref, flush = prepare()
    baseline_info, baseline_blob = assemble(BASE)
    baseline = Variant(baseline_info, a, b, (baseline_info, baseline_blob))
    torch.testing.assert_close(baseline.out, ref, rtol=0.01, atol=0.01)

    outpath = DIR / "bo_measured.jsonl"
    history = []
    with ThreadPoolExecutor(4) as executor, outpath.open("x") as out:
        for batch in range(batches):
            if batch:
                chosen = acquire(X, measured, [r["relative"] for r in history], batch_size, rng)
            selected = [pool[i] for i in chosen]
            built = list(executor.map(assemble, [row["config"] for row in selected]))
            before = gpu_status()
            runners = [Variant(row, a, b, binary) for row, binary in zip(selected, built)]
            for row, runner in zip(selected, runners):
                assert torch.equal(baseline.out, runner.out), row["config"]
            warm(baseline, flush)
            samples = time_batch([baseline, *runners], flush, 1, rng)
            after = gpu_status()
            baseline_mean = mean(samples[0])
            base_record = {
                "batch": batch,
                "control": True,
                "config": BASE,
                "us": samples[0],
                "mean_us": baseline_mean,
                "sd_us": stdev(samples[0]),
                "before": before,
                "after": after,
            }
            print(json.dumps(base_record), file=out, flush=True)
            for idx, (row, values) in enumerate(zip(selected, samples[1:])):
                record = {
                    **row,
                    "batch": batch,
                    "control": False,
                    "us": values,
                    "mean_us": mean(values),
                    "sd_us": stdev(values),
                    "baseline_us": baseline_mean,
                    "relative": mean(values) / baseline_mean,
                    "repeat": 1,
                    "correct": True,
                    "before": before,
                    "after": after,
                }
                print(json.dumps(record), file=out, flush=True)
                history.append(record)
                measured.append(chosen[idx])
            for runner in runners:
                runner.close()
            leader = min(history, key=lambda row: row["relative"])
            print(
                "BO batch", batch + 1, "of", batches,
                "measured", len(history), "unique binaries", len(pool),
                "batch baseline us", round(baseline_mean, 4),
                "best id", leader["id"], "best relative", round(leader["relative"], 6),
                "gpu", after, flush=True,
            )
    baseline.close()


if __name__ == "__main__":
    run()
