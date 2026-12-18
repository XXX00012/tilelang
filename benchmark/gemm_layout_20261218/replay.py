"""Recheck the original CLI in separate Python processes after selecting a layout."""

import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = 6


def replay(out):
    with (out / "commands.jsonl").open("x") as dest:
        for pair in range(PAIRS):
            order = ["auto", "manual"] if pair % 2 == 0 else ["manual", "auto"]
            for mode in order:
                cmd = ["bash", str(HERE / "run.sh"), "example"]
                if mode == "manual":
                    cmd.append(str(out / "best_config.json"))
                output = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
                ms = float(re.search(r"tilelang Latency: ([0-9.eE+-]+)ms", output).group(1))
                print(json.dumps(dict(pair=pair, mode=mode, ms=ms, output=output)), file=dest, flush=True)
                print(pair, mode, ms, flush=True)


def summarize(out):
    rows = list(map(json.loads, (out / "commands.jsonl").read_text().splitlines()))
    values = {(row["pair"], row["mode"]): row["ms"] for row in rows}
    assert len(rows) == len(values) == 2 * PAIRS
    data = np.array([[values[i, "auto"], values[i, "manual"]] for i in range(PAIRS)])
    assert np.all(np.isfinite(data) & (data > 0))
    auto, manual = np.median(data, axis=0)
    # Only six pairs, so enumerate all 6**6 bootstrap draws.
    draws = data[np.array(list(itertools.product(range(PAIRS), repeat=PAIRS)))]
    a, b = np.median(draws, axis=1).T
    result = dict(
        command="python examples/gemm/example_gemm.py",
        pairs=PAIRS,
        baseline_median_ms=auto,
        best_manual_median_ms=manual,
        latency_reduction_percent=100 * (1 - manual / auto),
        latency_reduction_bootstrap95_percent=np.percentile(100 * (1 - b / a), [2.5, 97.5]).tolist(),
        speedup=auto / manual,
    )
    (out / "command_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    output_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "results"
    replay(output_dir)
    summarize(output_dir)
