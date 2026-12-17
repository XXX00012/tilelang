import os, json, random, math, time, hashlib, traceback
from pathlib import Path
from examples.gemm.example_gemm import matmul
from tilelang.cuda.compile_options.kernel import KERNEL_VALUES, get_kernel_options
import torch
base = dict(KERNEL_VALUES)
key = list(base)
assert len(key)==22
space = {k: [v,not v] if isinstance(v,bool) else {
    'config_index_bitwidth':[32,64],
    'enable_auto_warp_specialization':[None,'role_based'],
    'layout_cost_model':[None,'io-aware','register-count'],
    'merge_static_smem':[None,True,False],
}[k] for k,v in base.items()}
root=Path(os.environ["G"])
datalog = root / 'trials.jsonl'
def records():
    return list(map(json.loads,datalog.read_text().splitlines())) if datalog.exists() else []
def make(cfg):
    KERNEL_VALUES.update(cfg)
    k = matmul.compile(M=1024,N=1024,K=1024,block_M=128,block_N=128,block_K=32)
    for opt,val in get_kernel_options().items():
        if opt not in k.pass_configs or k.pass_configs[opt] != val: raise RuntimeError((opt,val,k.pass_configs))
    return k
def fingerprint(k):
    code = k.get_kernel_source()
    sig=hashlib.sha256(code.encode()).hexdigest()[:16]
    if not (root/(sig+'.cu')).exists(): (root/(sig+'.cu')).write_text(code)
    return sig

def precompile(cfg):
    start=time.time()
    try:
        kern=make(cfg)
        sig=fingerprint(kern)
        print('cache',sig,round(time.time()-start,2),[key.index(k) for k in base if cfg[k]!=base[k]],flush=True)
        return sig
    except Exception as exc:
        print('precompilation error',str(exc)[-280:],flush=True)
        return None
    finally:
        KERNEL_VALUES.update(base)
def initials():
    return [base]+[dict(base,**{name:x}) for name in key for x in space[name][1:]]
if __name__=='__main__':
    from multiprocessing import get_context
    old=records()
    tasks=[cfg for cfg in initials() if not any(row['config']==cfg for row in old)]
    tasks=tasks[1:]
    tasks.sort(key=lambda c:not any(c[key[j]]!=base[key[j]] for j in (6,8,18,20)))
    with get_context('spawn').Pool(6) as pool:
        pool.map(precompile,tasks,chunksize=1)
