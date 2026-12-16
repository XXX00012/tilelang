"""Compare the fastest five-launch mean with the independent finalist."""

import json
from verify import DIR, read, run_comparison

if __name__ == "__main__":
    original = json.loads((DIR / "verification.json").read_text())
    checked = original["confirmation"]
    best = min(checked, key=lambda x: x["mean_us"])
    raw = [
        d
        for path in ["search", "refine", "coverage", "aliases"]
        for d in read(DIR / (path + ".jsonl"))
        if not d["control"]
    ]
    selected = {d["id"]: d for d in [checked[0], checked[1], best, min(raw, key=lambda r: r["mean_us"])]}
    run_comparison(selected, final=True)
