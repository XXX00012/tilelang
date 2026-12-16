"""Check the experiment and export human-readable parameters and five-run CSVs."""

import csv
import json
from math import isclose
from statistics import mean
from pathlib import Path
import os

DATA = Path(os.environ.get("PTXAS_BO_RUN_DIR", Path(__file__).resolve().parents[1] / "data"))
OUT = DATA if "PTXAS_BO_RUN_DIR" in os.environ else DATA.parent


def read(name):
    return [json.loads(line) for line in (DATA / (name + ".jsonl")).read_text().splitlines()]


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row(r):
    assert len(r["us"]) == 5 and isclose(mean(r["us"]), r["mean_us"], abs_tol=1e-10)
    return dict(
        id=r["id"],
        mean_us=round(r["mean_us"], 7),
        sd_us=round(r["sd_us"], 7),
        **{f"run_{i}_us": round(v, 7) for i, v in enumerate(r["us"], 1)},
        baseline_us=round(r["mean_us"] / r["relative"], 7),
        latency_reduction_pct=round(100 * (1 - r["relative"]), 6),
        speedup=round(1 / r["relative"], 7),
        **{k: "None" if v is None else v for k, v in r["config"].items()},
    )


def python_dict(name, c):
    return name + " = {\n" + "".join(f'    "{k}": {v!r},\n' for k, v in c.items()) + "}\n"


def main():
    catalog = read("combined")
    valid = {r["id"]: r for r in catalog if "sha" in r}
    assert len({tuple(d["config"].items()) for d in catalog}) == len(catalog)
    measured = []
    for source in ("search", "refine", "coverage", "aliases"):
        for d in read(source):
            if d["control"]:
                base = d["mean_us"]
                continue
            assert d["correct"] and d["repeat"] == 1
            assert isclose(d["relative"], d["mean_us"] / base)
            assert d["sha"] == valid[d["id"]]["sha"] and d["config"] == valid[d["id"]]["config"]
            measured.append(
                dict(
                    row(d),
                    stage=source,
                    batch=d["batch"],
                    registers=d["registers"],
                    spill_store=d["spill_store"],
                    spill_load=d["spill_load"],
                    sha256=d["sha"],
                )
            )
    assert len(measured) == len(valid) and {r["id"] for r in measured} == set(valid)
    save_csv("trials.csv", sorted(measured, key=lambda r: r["mean_us"]))
    comparison = json.loads((DATA / "comparison.json").read_text())
    finals = [dict(protocol=protocol, **row(d)) for protocol, rows in comparison.items() for d in rows]
    save_csv("final.csv", finals)
    best = min(comparison["single"], key=lambda d: d["mean_us"])
    equivalent = json.loads((DATA / "equivalent.json").read_text())
    text = '"""Per-kernel settings for example_gemm.py on SM 89 using CUDA 13.0.88."""\n\n'
    text += python_dict("PTXAS_VALUES", best["config"])
    if best["sha"] == equivalent["sha"]:
        text += "\n# Verified identical .text.matmul_kernel for this GEMM.\n"
        text += python_dict("SIMPLIFIED", equivalent["config"])
    text += "\n# Candidate with the lowest initial five-launch mean, before paired retesting.\n"
    text += python_dict("RAW_MINIMUM", valid[min(measured, key=lambda r: r["mean_us"])["id"]]["config"])
    (OUT / "best_config.py").write_text(text)
    print(
        "Tested",
        len(measured),
        "rejected",
        len(catalog) - len(valid),
        "distinct code",
        len({r["sha256"] for r in measured}),
    )
    for phase, rows in comparison.items():
        print(phase, [(r["id"], round(r["mean_us"], 5), round((1 - r["relative"]) * 100, 4)) for r in rows])


if __name__ == "__main__":
    main()
