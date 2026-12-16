"""Measure every remaining parameter tuple, including identical binaries."""

from concurrent.futures import ThreadPoolExecutor
from itertools import batched
import json
import random
from statistics import mean, stdev
from search import DIR, SEED, read, prepare, Variant, warm, time_batch, gpu_status, torch
from assemble import assemble


def main():
    rows = [d for path in ("search", "refine", "coverage") for d in read(DIR / (path + ".jsonl")) if not d["control"]]
    seen = {d["id"] for d in rows}
    compiled = [d for d in read(DIR / "combined.jsonl") if "sha" in d]
    assert set(r["sha"] for r in rows) == set(r["sha"] for r in compiled)
    pending = [d for d in compiled if d["id"] not in seen]
    rng = random.Random(SEED + 31)
    rng.shuffle(pending)
    a, b, ref, flush = prepare()
    baseline = Variant(rows[0], a, b)
    torch.testing.assert_close(baseline.out, ref, rtol=0.01, atol=0.01)
    with ThreadPoolExecutor(5) as executor, (DIR / "aliases.jsonl").open("x") as out:
        for batch, group in enumerate(batched(pending, 64)):
            blobs = list(executor.map(assemble, [d["config"] for d in group]))
            runners = [Variant(d, a, b, blob) for d, blob in zip(group, blobs)]
            for v, d in zip(runners, group):
                assert torch.equal(v.out, baseline.out), d
            before = gpu_status()
            warm(baseline, flush)
            samples = time_batch([baseline, *runners], flush, 1, rng)
            after = gpu_status()
            base = mean(samples[0])
            for j, (d, v) in enumerate(zip([rows[0], *group], samples)):
                rec = dict(
                    d,
                    phase="same_code",
                    batch=batch,
                    control=(j == 0),
                    before=before,
                    after=after,
                    us=v,
                    mean_us=mean(v),
                    sd_us=stdev(v),
                    relative=mean(v) / base,
                    repeat=1,
                    correct=True,
                )
                print(json.dumps(rec), file=out, flush=True)
            for run in runners:
                run.close()
            print("batch", batch, "base", base, "done", min(64 * (batch + 1), len(pending)), after, flush=True)
    baseline.close()


if __name__ == "__main__":
    main()
