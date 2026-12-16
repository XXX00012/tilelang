"""Discrete Gaussian process BO with expected improvement and batch diversity."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
from statistics import mean, stdev

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from assemble import DIR, BASE, SEED, LOAD, STORE, assemble
from measure import prepare, gpu_status, time_batch, Variant, torch


def features(d):
    c = d["config"]
    level = (
        c["opt-level"]
        if c["opt-level"] is not None
        else {None: 3, "0": 3, "min": 1, "mid": 1, "max": 0}[c["Ofast-compile"]]
    )

    def val(k, fallback):
        return c[k] if c[k] is not None else fallback

    def onehot(v, vals, scale):
        return [scale * (v == x) for x in vals]

    return [
        d["registers"] / 15,
        math.log(d["bytes"] / 11904) * 4,
        (d["bytes"] % 1024) / 2048,
        0.5 * math.log1p(d["spill_store"] + d["spill_load"]),
        1.2 * (d["spill_store"] > 0),
        *onehot(level, [0, 1, 2, 3], 0.38),
        0.45 * (level == 1),
        0.35 * val("allow-expensive-optimizations", level >= 2),
        val("register-usage-level", 5) / 18,
        *onehot(c["force-load-cache"] or val("def-load-cache", "ca"), LOAD, 0.12),
        *onehot(c["force-store-cache"] or val("def-store-cache", "wb"), STORE, 0.25),
        0.04 * (c["force-load-cache"] is not None),
        0.04 * (c["force-store-cache"] is not None),
        min(val("maxrregcount", 255), 232) / 65,
        val("minnctapersm", 1) / 10,
        val("regAllocOptLevel", 2) / 24,
        0.03 * val("fmad", True),
        0.14 * bool(c["disable-optimizer-constants"]),
        0.02 * bool(c["optimize-float-atomics"]),
        0.15 * bool(c["dont-merge-basicblocks"]),
        0.3 * bool(c["return-at-end"]),
        *onehot(c["Ofast-compile"], ["min", "mid", "max"], 0.14),
        0.02 * val("split-compile", 1),
    ]


def covariance(x, y):
    # Sum of Matérn-5/2 kernels describing register use, code size, and compiler flags.
    def matern(z):
        return (1 + z + z * z / 3) * np.exp(-z)

    return 0.68 * matern(cdist(x[:, :5], y[:, :5]) * 1.8) + 0.32 * matern(cdist(x, y) * 1.6)


def acquire(X, seen, targets, k, rng):
    idx = np.array([i for i in range(len(X)) if i not in seen])
    x = X[seen]
    y = np.log(np.array(targets))
    # Keep very slow spilling variants from swamping sub-percent gains.
    cap = np.min(y) + 0.08
    y = np.minimum(y, cap)
    center = np.median(y)
    y = (y - center) / 0.024
    K = covariance(x, x)
    K.flat[:: len(x) + 1] += (0.004 / 0.024) ** 2
    cf = cho_factor(K, lower=True)
    Kx = covariance(x, X[idx])
    mu = Kx.T @ cho_solve(cf, y)
    v = solve_triangular(cf[0], Kx, lower=True)
    sigma = np.sqrt(np.maximum(1 - (v * v).sum(axis=0), 1e-9))
    improve = np.min(y) - mu - 0.01
    z = improve / sigma
    ei = improve * ndtr(z) + sigma * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    selection = []
    weight = np.ones(len(idx))
    for j in range(min(k, len(idx))):
        if j % 8 == 7:
            i = rng.choice(np.flatnonzero(weight > 0))
        elif j % 8 == 6:
            i = np.argmax(sigma * weight)
        elif j % 8 in (1, 3, 5):
            i = np.argmax(np.exp(-5 * mu) * weight)
        else:
            i = np.argmax(np.where(weight > 0, ei * weight, -np.inf))
        selection.append(int(idx[i]))
        weight *= np.maximum(0.04, 1 - covariance(X[idx], X[idx[i : i + 1]]).ravel() ** 4)
        weight[i] = 0
    assert len(set(selection)) == len(selection)
    return selection


def warm(run, flush):
    for _ in range(1120):
        flush()
        run()
    torch.cuda.synchronize()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run(args):
    rng = random.Random(SEED)
    rows = read(DIR / args.source)
    data = {}
    for d in rows:
        if "sha" in d:
            data.setdefault(d["sha"], d)
    measured = read(DIR / args.history) if args.history else []
    history = {r["sha"]: r for r in measured if not r["control"]}
    data.update(history)
    pool = list(data.values())
    seen = [i for i, d in enumerate(pool) if d["sha"] in history]
    targets = [history[pool[i]["sha"]]["relative"] for i in seen]
    X = np.asarray([features(r) for r in pool], dtype=float)
    print("Total, history", len(pool), len(seen), flush=True)
    a, b, ref, flush = prepare()
    baseline = Variant(rows[0], a, b)
    torch.testing.assert_close(baseline.out, ref, rtol=0.01, atol=0.01)
    rnd = random.Random(SEED + 11)
    outpath = DIR / args.dest
    with ThreadPoolExecutor(4) as executor, outpath.open("x") as out:
        for batch in range(args.batches):
            if len(seen) == len(pool):
                break
            phase = "gp_ei"
            if len(seen) == 0:
                phase = "initial"
                seed = [0, 1]
                for cap in [160, 168, 176, 184, 192, 200, 208, 216, 224, None]:
                    for lev in [1, None]:
                        item = BASE | {"maxrregcount": cap, "opt-level": lev}
                        j = next((i for i, x in enumerate(pool) if x["config"] == item), None)
                        if j is not None and j not in seed:
                            seed.append(j)
                pick = seed + rng.sample([i for i in range(len(pool)) if i not in seed], args.batch_size - len(seed))
            else:
                pick = acquire(X, seen, targets, args.batch_size, rng)
            # Keep cuModuleLoadData in the main thread, using the PyTorch primary context.
            selected = [pool[i] for i in pick]
            built = list(executor.map(assemble, [d["config"] for d in selected]))
            before = gpu_status()
            runners = [Variant(d, a, b, compiled) for d, compiled in zip(selected, built)]
            for i, v in enumerate(runners):
                assert torch.equal(baseline.out, v.out), selected[i]
            warm(baseline, flush)
            samples = time_batch([baseline, *runners], flush, args.repeat, rnd)
            after = gpu_status()
            base = mean(samples[0])
            for j, (d, v) in enumerate(zip([rows[0], *selected], samples)):
                rec = dict(
                    d,
                    phase=phase,
                    batch=batch,
                    control=(j == 0),
                    before=before,
                    after=after,
                    us=v,
                    mean_us=mean(v),
                    sd_us=stdev(v),
                    relative=mean(v) / base,
                    repeat=args.repeat,
                    correct=True,
                )
                print(json.dumps(rec), file=out, flush=True)
                if j:
                    targets.append(rec["relative"])
            seen.extend(pick)
            for v in runners:
                v.close()
            winner = pool[seen[int(np.argmin(targets))]]
            print(
                phase,
                batch,
                "measured",
                len(seen),
                "base",
                round(base, 4),
                "best_id",
                winner["id"],
                "relative",
                round(min(targets), 6),
                "last",
                after,
                flush=True,
            )
    baseline.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="catalog.jsonl")
    p.add_argument("--history")
    p.add_argument("--dest", default="search.jsonl")
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--repeat", type=int, default=1)
    run(p.parse_args())
