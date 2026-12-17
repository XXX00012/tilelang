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

torch.manual_seed(8421)
a=torch.randn(1024,1024).cuda().half()
b=torch.randn(1024,1024).cuda().half()
default_kernel=make(base)
reference = default_kernel(a,b)
base_sig=fingerprint(default_kernel)
print('default code',base_sig,torch.cuda.get_device_name())
def measure(cfg,phase,logfile=datalog):
    start=time.time()
    rec=dict(phase=phase,config=cfg,ms=None,source=None)
    try:
        k=make(cfg)
        rec['source']=fingerprint(k)
        for _ in range(3 if cfg['disable_thread_storage_sync'] else 1):
            c=k(a,b)
            if not torch.equal(c,reference):
                rec['error']='output_mismatch'
                rec['mismatch']=int((c!=reference).sum())
                break
        else:
            latency=k.get_profiler().do_bench(backend='cupti')
            if not 0 < latency < 10: raise ValueError('Unexpected time: %r'%latency)
            rec['ms']=float(latency)
    except Exception as exc:
        rec['error']=str(exc)[-320:]
        with open(root/'errors.log','a') as f: traceback.print_exc(file=f)
    finally:
        KERNEL_VALUES.update(base)
    rec['elapsed']=round(time.time()-start,3)
    with open(logfile,'a') as f: print(json.dumps(rec),file=f)
    print(phase,rec['source'],rec['ms'] or rec.get('error'),rec['elapsed'],[key.index(k) for k in key if cfg[k]!=base[k]],flush=True)
    return rec
if __name__=='__main__':
    old=records()
    for cfg in [base]+[dict(base,**{name:x}) for name in key for x in space[name][1:]]:
        if not any(row['config']==cfg for row in old): measure(cfg,'initial')
