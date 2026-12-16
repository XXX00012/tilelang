"""Propose explicit compiler options and check compatibility with the real assembler."""
from itertools import product
import json
import random
import warnings
from assemble import BASE, DIR, NAMES, LOAD, STORE, ROOT, assemble, catalog

warnings.filterwarnings("ignore", message="--minnctapersm is ignored.*")
warnings.filterwarnings("ignore", message="--Ofast-compile can conflict.*")
PREVIOUS = json.loads((ROOT/"ptxas_bo/data/comparison.json").read_text())["single"][2]["config"]
assert len(PREVIOUS)==17 and list(PREVIOUS)==NAMES
START = PREVIOUS | {"allow-expensive-optimizations":False,"def-store-cache":"cs","force-load-cache":"cg",
                     "opt-level":1,"minnctapersm":1}

def generate(n=2048):
    rng=random.Random(91717)
    candidates=[START]
    modes=[]
    with (DIR/"modes.jsonl").open("x") as out:
        for level,fast,exp in product(range(4),["0","min","mid","max"],[True,False]):
            mode={"opt-level":level,"Ofast-compile":fast,"allow-expensive-optimizations":exp}
            trial=START|mode
            info,_=assemble(trial)
            print(json.dumps(info),file=out)
            if "sha" in info:
                modes.append(mode)
                if trial!=START:
                    candidates.append(trial)
    print("Valid modes",len(modes),flush=True)
    levels=[*range(64,160,8),*range(160,256)]
    for limit in levels:
        for op in [1,2]:
            trial=START|{"maxrregcount":limit,"opt-level":op,"Ofast-compile":"0"}
            if trial not in candidates:
                candidates.append(trial)
    keys={tuple(c.values()) for c in candidates}
    while len(candidates)<n:
        c=dict(zip(NAMES,[
            rng.randrange(11),True,rng.choice(LOAD),rng.choice(STORE),rng.choice(LOAD),rng.choice(STORE),
            1,rng.choice(levels),rng.randrange(6),rng.randint(1,12),
            *[rng.choice([False,True]) for _ in range(5)],"0",rng.choice([1,2,4,8])],strict=True))
        c.update(rng.choice(modes))
        assert None not in c.values()
        if tuple(c.values()) not in keys:
            candidates.append(c)
            keys.add(tuple(c.values()))
    assert len(candidates)==len(keys)
    return candidates

if __name__=="__main__":
    catalog(generate(),DIR/"pool.jsonl")
