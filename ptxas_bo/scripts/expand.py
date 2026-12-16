"""Expand the discrete BO pool around the best observed parameter combinations."""

from assemble import DIR, NAMES, SEED, LOAD, STORE, change, catalog
import json
import random


def read(file):
    return [json.loads(line) for line in (DIR / file).read_text().splitlines()]


history = sorted([d for d in read("search.jsonl") if not d["control"]], key=lambda d: d["relative"])
assert len(history) == 512
r = random.Random(SEED + 5)
raw = read("catalog.jsonl")
seen = {tuple(d["config"].values()) for d in raw}
new = []


def add(c):
    if c["allow-expensive-optimizations"] == False and c["Ofast-compile"] == "max":
        return
    if c["force-load-cache"] is not None:
        c["def-load-cache"] = None
    if c["force-store-cache"] is not None:
        c["def-store-cache"] = None
    key = tuple(c.values())
    if key not in seen:
        seen.add(key)
        new.append(c.copy())


for d in history[:10]:
    best = d["config"]
    # Cover distinct store/load policies around each incumbent.
    for l in [None, *LOAD]:
        for s in [None, *STORE]:
            add(best | {"def-load-cache": None, "def-store-cache": None, "force-load-cache": l, "force-store-cache": s})
    for k in NAMES:
        add(best | {k: None})
    for m in range(170, 227):
        add(best | {"maxrregcount": m, "minnctapersm": None})
while len(new) < 2048:
    c = r.choice(history[:80])["config"].copy()
    for g in r.sample(range(13), r.randint(2, 9)):
        change(c, g, r)
    if r.random() < 0.55:
        c.update({"maxrregcount": r.randint(170, 228), "minnctapersm": None})
    add(c)
catalog(new, DIR / "extra.jsonl")
with (DIR / "combined.jsonl").open("w") as f:
    for i, d in enumerate(raw + read("extra.jsonl")):
        d["id"] = i
        print(json.dumps(d), file=f)
