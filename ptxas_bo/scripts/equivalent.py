"""Find settings that reproduce the winning machine code with fewer compiler flags."""

import json
from statistics import mean, stdev
from functools import partial
import random

from assemble import DIR, SEED, assemble
from verify import full_compile, prepare, warm, gpu_status, torch, time_batch


def main():
    report = json.loads((DIR / "verification.json").read_text())
    best = min(report["confirmation"], key=lambda x: x["mean_us"])
    cfg = best["config"].copy()
    changes = []
    for key in cfg:
        if cfg[key] is not None:
            row, _ = assemble(cfg | {key: None})
            match = row.get("sha") == best["sha"] and row.get("registers") == best["registers"]
            changes.append(dict(key=key, dropped=match, sha=row.get("sha")))
            if match:
                cfg[key] = None
    minimal, _ = assemble(cfg)
    minimal["id"] = "simplified"
    assert minimal["sha"] == best["sha"] and minimal["registers"] == best["registers"]
    print("equivalent", cfg, flush=True)
    a, b, ref, flush = prepare()
    rows = [report["single"][0], best, minimal]
    kernels = [full_compile(row) for row in rows]
    runners = [partial(k, a, b) for k in kernels]
    baseline = runners[0]()
    torch.testing.assert_close(baseline, ref, rtol=0.01, atol=0.01)
    assert all(torch.equal(run(), baseline) for run in runners)
    x, y = torch.randint(-2, 3, (2, 1024, 1024), device="cuda").half()
    int_ref = (x.float() @ y.float()).half()
    assert all(torch.equal(k(x, y), int_ref) for k in kernels)
    rng = random.Random(SEED + 80)
    warm(runners[0], flush)
    warm(runners[0], flush)
    time_batch(runners, flush, 2, rng)
    output = dict(changes=changes, config=cfg, sha=minimal["sha"], correct=True)
    for count, label in [(1, "single"), (128, "confirmation")]:
        warm(runners[0], flush)
        before = gpu_status()
        samples = time_batch(runners, flush, count, rng)
        after = gpu_status()
        results = [
            dict(id=row["id"], us=v, mean_us=mean(v), sd_us=stdev(v), repeat=count, before=before, after=after)
            for row, v in zip(rows, samples)
        ]
        print(label, results, flush=True)
        output[label] = results
    (DIR / "equivalent.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
