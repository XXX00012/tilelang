"""Check the leading candidates with balanced comparisons on the same device."""

from concurrent.futures import ThreadPoolExecutor
import random
from statistics import mean, stdev
import json
from search import DIR, SEED, read, prepare, Variant, warm, time_batch, gpu_status, torch
from assemble import assemble


def measure():
    rows = [d for path in ["search", "refine", "coverage"] for d in read(DIR / (path + ".jsonl")) if not d["control"]]
    assert (
        len(rows)
        == len({r["sha"] for r in rows})
        == len({r["sha"] for r in read(DIR / "combined.jsonl") if "sha" in r})
    )
    # Include both fastest raw means and fastest paired means.
    choices = {d["id"]: d for d in rows[:2]}
    for key in ["relative", "mean_us"]:
        for d in sorted(rows, key=lambda x: x[key])[:64]:
            choices[d["id"]] = d
    rs = list(choices.values())
    print("finalists", len(rs), flush=True)
    rng = random.Random(SEED + 7)
    a, b, ref, flush = prepare()
    with ThreadPoolExecutor(4) as executor:
        built = list(executor.map(assemble, [d["config"] for d in rs]))
    runners = [Variant(d, a, b, code) for d, code in zip(rs, built)]
    torch.testing.assert_close(runners[0].out, ref, rtol=0.01, atol=0.01)
    for d, v in zip(rs, runners):
        assert torch.equal(v.out, runners[0].out), d
    warm(runners[0], flush)
    warm(runners[0], flush)
    before = gpu_status()
    samples = time_batch(runners, flush, 32, rng)
    after = gpu_status()
    top = []
    with (DIR / "shortlist.jsonl").open("x") as f:
        for d, v in zip(rs, samples):
            rec = dict(
                id=d["id"],
                config=d["config"],
                sha=d["sha"],
                registers=d["registers"],
                flags=d["flags"],
                before=before,
                after=after,
                us=v,
                mean_us=mean(v),
                sd_us=stdev(v),
                relative=mean(v) / mean(samples[0]),
                repeat=32,
                correct=True,
            )
            print(json.dumps(rec), file=f)
            top.append((mean(v), d["id"], stdev(v)))
    for v in runners:
        v.close()
    print(before, after, "references", top[:2], "top", sorted(top)[:14], flush=True)


if __name__ == "__main__":
    measure()
