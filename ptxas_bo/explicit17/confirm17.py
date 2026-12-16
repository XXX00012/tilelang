"""Paired five-sample confirmation for the leading explicit configurations."""

import json
import random
from statistics import mean, stdev
from concurrent.futures import ThreadPoolExecutor

from assemble import BASE, DIR, SEED, assemble
from measure import Variant, gpu_status, prepare, time_batch, torch
from search import read, warm


def run(top_n=16):
    rows = [r for r in read(DIR / "bo_measured.jsonl") if not r["control"]]
    by_sha = {}
    for row in rows:
        by_sha[row["sha"]] = row
    finalists = sorted(by_sha.values(), key=lambda row: row["relative"])[:top_n]
    assert all(len(r["config"]) == 17 and all(v is not None for v in r["config"].values()) for r in finalists)

    a, b, ref, flush = prepare()
    base_info, base_blob = assemble(BASE)
    baseline = Variant(base_info, a, b, (base_info, base_blob))
    torch.testing.assert_close(baseline.out, ref, rtol=0.01, atol=0.01)
    with ThreadPoolExecutor(4) as executor:
        built = list(executor.map(assemble, [row["config"] for row in finalists]))
    runners = [Variant(row, a, b, blob) for row, blob in zip(finalists, built)]
    for row, runner in zip(finalists, runners):
        assert torch.equal(baseline.out, runner.out), row["config"]

    rng = random.Random(SEED + 1777)
    warm(baseline, flush)
    time_batch([baseline, *runners], flush, 2, rng)  # Initialize CUPTI outside the confirmation samples.
    warm(baseline, flush)
    before = gpu_status()
    samples = time_batch([baseline, *runners], flush, 1, rng)
    after = gpu_status()

    records = []
    baseline_mean = mean(samples[0])
    records.append({"control": True, "config": BASE, "us": samples[0], "mean_us": baseline_mean,
                    "sd_us": stdev(samples[0]), "before": before, "after": after})
    for row, values in zip(finalists, samples[1:]):
        records.append({"control": False, "id": row["id"], "config": row["config"], "sha": row["sha"],
                        "us": values, "mean_us": mean(values), "sd_us": stdev(values),
                        "relative": mean(values) / baseline_mean, "baseline_us": baseline_mean,
                        "before": before, "after": after})
    (DIR / "confirmation17.json").write_text(json.dumps(records, indent=2) + "\n")
    for runner in runners:
        runner.close()
    baseline.close()
    for row in sorted(records[1:], key=lambda row: row["mean_us"]):
        print(row["id"], round(row["mean_us"], 6), round(row["relative"], 7), row["us"], row["config"], flush=True)
    print("BASELINE", round(baseline_mean, 6), samples[0], before, after, flush=True)


if __name__ == "__main__":
    run()
