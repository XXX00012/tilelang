"""Build the candidate set on the same PTX and check the actual machine code."""

import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(os.environ.get("PTXAS_BO_RUN_DIR", ROOT / "ptxas_bo" / "data"))
spec = importlib.util.spec_from_file_location("tl_ptxas", ROOT / "tilelang/cuda/compile_options/ptxas.py")
ptxas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ptxas)
NAMES = list(ptxas.PTXAS_VALUES)
assert len(NAMES) == 17
BASE = dict.fromkeys(NAMES)
FILE = ptxas.PTXAS_VALUES.copy()
SEED = 409017
AS = Path(os.environ["CUDA_HOME"]) / "bin/ptxas"
VERSION = tuple(
    map(int, re.search(r"V(\d+\.\d+\.\d+)", subprocess.check_output([AS, "--version"], text=True))[1].split("."))
)
assert VERSION == (13, 0, 88)
warnings.filterwarnings("ignore", message="--force-.*can override.*")
LOAD = ["ca", "cg", "cs", "lu", "cv"]
STORE = ["wb", "cg", "cs", "wt"]
LEVEL = [None, 0, 1, 2, 3, "min", "mid", "max"]
LIMITS = [None, *range(64, 160, 8), *range(160, 256), *(-x for x in range(1, 13))]


# A forced modifier suppresses the matching default. Sample either form.
def change(c, group, r):
    if group == 0:
        c[NAMES[0]] = r.choice([None, *range(11)])
    elif group == 1:
        c[NAMES[1]] = r.choice([None, False, True])
    elif group in (2, 3):
        mods = LOAD if group == 2 else STORE
        c[NAMES[group]] = c[NAMES[group + 2]] = None
        c[NAMES[group + r.choice([0, 2])]] = r.choice([None, *mods])
    elif group == 4:
        lev = r.choice(LEVEL)
        c["opt-level"] = None if isinstance(lev, str) else lev
        c["Ofast-compile"] = lev if isinstance(lev, str) else r.choice([None, "0"])
    elif group == 5:
        lim = r.choice(LIMITS)
        c["maxrregcount"] = lim if lim and lim > 0 else None
        c["minnctapersm"] = -lim if lim and lim < 0 else None
    elif group == 6:
        c["regAllocOptLevel"] = r.choice([None, *range(6)])
    elif group in range(7, 12):
        c[NAMES[group + 3]] = r.choice([False, True])
    else:
        c["split-compile"] = r.choice([None, 1, 2, 4, 8])


def generate(n=1536):
    r = random.Random(SEED)
    configs = [BASE, FILE]
    for level in [None, 0, 1, 2, 3]:
        for limit in [None, 128, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 255]:
            configs.append(BASE | {"opt-level": level, "maxrregcount": limit})
    for name, values in zip(
        NAMES,
        [
            range(11),
            [False, True],
            LOAD,
            STORE,
            LOAD,
            STORE,
            range(4),
            LIMITS[1:-12],
            range(6),
            range(1, 13),
            [False, True],
            *[[True] for _ in range(4)],
            ["0", "min", "mid", "max"],
            [1, 2, 4, 8],
        ],
        strict=True,
    ):
        for value in values:
            configs.append(BASE | {name: value})
    for l in ["min", "mid", "max", 0, 1, 2, 3]:
        for m in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
            for b in [False, True]:
                c = BASE | {"register-usage-level": m, "allow-expensive-optimizations": b}
                c["Ofast-compile" if isinstance(l, str) else "opt-level"] = l
                configs.append(c)
    configs = list({tuple(c.values()): c for c in configs}.values())
    while len(configs) < n:
        c = BASE.copy()
        for g in range(13):
            change(c, g, r)
        configs.append(c)
    return configs


def digest(blob):
    # ELF64 little-endian section table. Ignore source paths and debug records.
    assert blob[:6] == b"\x7fELF\x02\x01"
    offset = struct.unpack_from("<Q", blob, 40)[0]
    size, count, strings = struct.unpack_from("<3H", blob, 58)

    def section(i):
        p, n = struct.unpack_from("<QQ", blob, offset + size * i + 24)
        return blob[p : p + n]

    names = section(strings)
    for i in range(count):
        pos = struct.unpack_from("<I", blob, offset + size * i)[0]
        if names[pos:].split(b"\0", 1)[0] == b".text.matmul_kernel":
            text = section(i)
            return hashlib.sha256(text).hexdigest(), len(text)
    raise ValueError("missing .text.matmul_kernel")


def flags(c):
    cfg = {key: c[name] for key, name in ptxas.PTXAS_OPTIONS.items()}
    return ptxas.get_ptxas_options(cfg, cuda_version=VERSION)


def assemble(c):
    args = flags(c)
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        p = subprocess.run(
            [AS, "-arch=sm_89", "-m64", "--generate-line-info", "-v", *args, DIR / "gemm.ptx", "-o", f.name],
            capture_output=True,
            text=True,
            timeout=40,
        )
        if p.returncode:
            return dict(config=c, flags=args, error=p.stderr), None
        blob = Path(f.name).read_bytes()
    sha, n = digest(blob)
    reg, ss, sl = [
        int(re.search(pat, p.stderr)[1])
        for pat in (r"Used (\d+) registers", r"(\d+) bytes spill stores", r"(\d+) bytes spill loads")
    ]
    return (
        dict(
            config=c,
            flags=args,
            sha=sha,
            bytes=n,
            registers=reg,
            spill_store=ss,
            spill_load=sl,
            warnings=[s for s in p.stderr.splitlines() if "warning" in s],
        ),
        blob,
    )


def catalog(configs, file):
    seen = set()
    with concurrent.futures.ThreadPoolExecutor(4) as pool, file.open("w") as out:
        for i, (info, _) in enumerate(pool.map(assemble, configs)):
            print(json.dumps(dict(id=i, **info)), file=out, flush=True)
            if "sha" in info:
                seen.add(info["sha"])
            if (i + 1) % 128 == 0 or i + 1 == len(configs):
                print("compiled", i + 1, "unique", len(seen), flush=True)


if __name__ == "__main__":
    catalog(generate(), DIR / "catalog.jsonl")
