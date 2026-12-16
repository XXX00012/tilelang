"""Longer paired measurements for leading explicit configurations and default."""

import json
import random
from statistics import mean, stdev
from concurrent.futures import ThreadPoolExecutor

from assemble import BASE, DIR, SEED, assemble
from measure import Variant, gpu_status, prepare, time_batch, torch
from search import read, warm


def run(ids=(839, 931, 5, 1746), repeat=32):
    by_id = {}
    for row in read(DIR / "bo_measured.jsonl"):
        if not row["control"]:
            by_id.setdefault(row["id"], row)
    selected = [by_id[i] for i in ids]
    assert all(all(v is not None for v in r["config"].values()) for r in selected)

    a, b, ref, flush = prepare()
    base_info, base_blob = assemble(BASE)
    baseline = Variant(base_info, a, b, (base_info, base_blob))
    torch.testing.assert_close(baseline.out, ref, rtol=0.01, atol=0.01)
    with ThreadPoolExecutor(4) as executor:
        built = list(executor.map(assemble, [row["config"] for row in selected]))
    runners = [Variant(row, a, b, blob) for row, blob in zip(selected, built)]
    for row, runner in zip(selected, runners):
        assert torch.equal(baseline.out, runner.out), row["config"]

    rng = random.Random(SEED + 1732)
    warm(baseline, flush)
    time_batch([baseline, *runners], flush, 2, rng)
    warm(baseline, flush)
    before = gpu_status()
    samples = time_batch([baseline, *runners], flush, repeat, rng)
    after = gpu_status()
    base_mean = mean(samples[0])
    records = [{"control": True, "config": BASE, "us": samples[0], "mean_us": base_mean,
                "sd_us": stdev(samples[0]), "repeat": repeat, "before": before, "after": after}]
    for row, values in zip(selected, samples[1:]):
        records.append({"control": False, "id": row["id"], "config": row["config"], "sha": row["sha"],
                        "us": values, "mean_us": mean(values), "sd_us": stdev(values),
                        "relative": mean(values) / base_mean, "baseline_us": base_mean,
                        "repeat": repeat, "before": before, "after": after})
    (DIR / "extended17.json").write_text(json.dumps(records, indent=2) + "\n")
    for runner in runners:
        runner.close()
    baseline.close()
    for row in sorted(records[1:], key=lambda row: row["mean_us"]):
        print(row["id"], round(row["mean_us"], 6), round(row["relative"], 7), row["us"], flush=True)
    print("BASELINE", round(base_mean, 6), samples[0], before, after, flush=True)


if __name__ == "__main__":
    run()
