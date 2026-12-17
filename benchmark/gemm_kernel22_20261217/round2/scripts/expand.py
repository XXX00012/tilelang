from prep import *
from multiprocessing import get_context
from statistics import median
from scipy.special import ndtr
from scipy.linalg import solve_triangular
import numpy as np

out = root / 'round2'
out.mkdir(exist_ok=True)
trialfile = out / 'trials.jsonl'
space['config_index_bitwidth'] = [32, 64, None]
effective = dict(base, enable_lower_ldgstg=False)
stratum_indices = [key.index(k) for k in ('use_async_copy', 'enable_async_copy', 'disable_vectorize', 'disable_thread_storage_sync')]

def encode(cfg):
    vals=[]
    for name in key:
        v=cfg[name]
        if v is None and isinstance(base[name], bool): v=effective[name]
        vals.append(space[name].index(v))
    return tuple(vals)

def decode(x): return {k:space[k][int(v)] for k,v in zip(key,x)}
def rows(path): return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
def history(): return rows(root/'trials.jsonl') + rows(trialfile)

def feat(x):
    return np.concatenate([np.eye(len(space[k]))[x[:,i]] for i,k in enumerate(key)],axis=1)

def cov(A,B):
    dist=np.maximum(0,(A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*A@B.T)/2
    return .85*np.exp(-.28*dist)+.15*(1-dist/22)

def propose(h, step, num=32):
    rng=np.random.default_rng(883941+step)
    X=np.array([encode(r['config']) for r in h], dtype=np.int8)
    seen=set(map(tuple,X))
    same={}
    for r in h:
        if r['ms']:same.setdefault(r['source'],[]).append(r['ms'])
    fastest=min(map(median,same.values()))
    yy=np.array([np.log(median(same[r['source']])/fastest) if r['ms'] else 1.9 for r in h])
    # Keep training bounded. Retain fast observations, failed observations,
    # and a reproducible stratified sample across generated sources.
    train=set()
    groups={}
    for i,r in enumerate(h):groups.setdefault(r.get('source'),[]).append(i)
    for idxs in groups.values():
        train.update(rng.choice(idxs,min(3,len(idxs)),replace=False).tolist())
    train.update(np.argsort(yy)[:64].tolist())
    available=np.array(sorted(set(range(len(h)))-train))
    if len(train)<448 and len(available):
        train.update(rng.choice(available,min(448-len(train),len(available)),replace=False).tolist())
    if len(train)>512:train=set(rng.choice(sorted(train),512,replace=False).tolist())
    inds=np.array(sorted(train))
    y=yy[inds]
    center=float(y.mean())
    scale=max(.25,float(y.std()))
    y=(y-center)/scale
    A=feat(X[inds])
    n=24576
    pool=np.stack([rng.integers(len(space[k]),size=n) for k in key],axis=1).astype(np.int8)
    # Unbiased global pool plus mutations around diverse successful settings.
    top=X[np.argsort(yy)[:max(16,len(h)//3)]]
    near=top[rng.integers(len(top),size=n//3)]
    pool[:len(near)]=np.where(rng.random(near.shape)<.22,pool[:len(near)],near)
    cand=np.array(sorted(set(map(tuple,pool))-seen),dtype=np.int8)
    B=feat(cand)
    chol=np.linalg.cholesky(cov(A,A)+np.eye(len(A))*.015)
    proj=solve_triangular(chol,cov(A,B),lower=True,check_finite=False)
    alpha=solve_triangular(chol,y,lower=True,check_finite=False)
    mu=alpha@proj
    var=np.maximum(1-(proj*proj).sum(0),1e-9)
    # Quotas prevent the model from suppressing entire copy/vector/sync regions.
    # First 1024 proposals cover all 16 strata evenly. Later batches keep
    # four rotating exploration strata and devote remaining choices to EI.
    quota=list(range(16)) if step<32 else [(step*4+j)%16 for j in range(4)]
    rng.shuffle(quota)
    selected=[]
    directions=[]
    strata=sum(cand[:,j].astype(np.int32)*(1<<b) for b,j in enumerate(stratum_indices))
    for slot in range(num):
        sd=np.sqrt(np.maximum(var,1e-9))
        improvement=y.min()-mu-.01
        z=improvement/sd
        ei=improvement*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        # Alternate EI and upper-confidence exploration within required strata.
        if slot<len(quota):
            criterion=(-mu+2.5*sd) if step%2==0 else ei
            criterion=np.where(strata==quota[slot],criterion,-np.inf)
            kind='stratified_gp_ucb' if step%2==0 else 'stratified_expected_improvement'
        else:
            criterion=ei
            kind='expected_improvement'
        criterion[selected]=-np.inf
        i=int(criterion.argmax())
        selected.append(i)
        cross=cov(B[i:i+1],B).ravel()-proj[:,i]@proj
        for d in directions:cross-=d[i]*d
        direction=cross/np.sqrt(.015+var[i])
        var=np.maximum(var-direction*direction,1e-9)
        directions.append(direction)
    results=[]
    for slot,i in enumerate(selected):
        kind=('stratified_gp_ucb' if step%2==0 else 'stratified_expected_improvement') if slot<len(quota) else 'expected_improvement'
        results.append((decode(cand[i]), {'batch':step,'acquisition':kind,'stratum':int(strata[i]),'gp_training_count':len(inds),'predicted_log_ms':float(mu[i]*scale+center+np.log(fastest))}))
    return results

def run():
    from gemm_run import measure
    snapshot={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in ('examples/gemm/example_gemm.py','tilelang/cuda/compile_options/ptxas.py','tilelang/cuda/compile_options/tir.py','tilelang/cuda/compile_options/kernel.py')}
    meta={'algorithm':'categorical Gaussian process Bayesian optimization, expected improvement and GP-UCB with rotating copy/vectorization/synchronization strata','seed':883941,'new_config_budget':2048,'batches':64,'batch_size':32,'training_limit':512,'compile_workers':16,'space':space,'stratum_keys':[key[i] for i in stratum_indices],'source_sha256':snapshot,'started':time.strftime('%Y-%m-%d %H:%M:%S %z')}
    
    if (out/'metadata.json').exists():
        previous=json.loads((out/'metadata.json').read_text())
        meta['started']=previous['started']
        meta['resumed']=time.strftime('%Y-%m-%d %H:%M:%S %z')
        meta['restart_reason']='Increased CPU compiler workers from 8 to 16. Completed results were retained. The stopped process signaled inside CUPTI shutdown and crashed. The unfinished observation was discarded and will be re-evaluated.'
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    completed=rows(trialfile)
    completedkeys={encode(r['config']) for r in completed}
    with get_context('spawn').Pool(16) as pool:
        for step in range(64):
            proposalpath=out/f'batch_{step:03d}.json'
            if proposalpath.exists():batch=json.loads(proposalpath.read_text())
            else:
                t=time.time()
                batch=propose(history(),step)
                proposalpath.write_text(json.dumps(batch,indent=2))
                print('PROPOSE',step,'seconds',round(time.time()-t,2),flush=True)
            tasks=[(cfg,info,pool.apply_async(precompile,(cfg,))) for cfg,info in batch if encode(cfg) not in completedkeys]
            print('BATCH',step,'pending',len(tasks),'done',len(completedkeys),flush=True)
            while tasks:
                for cfg,info,task in list(tasks):
                    if not task.ready():continue
                    try:sig=task.get()
                    except Exception as exc:
                        sig=None
                        info['worker_error']=repr(exc)
                    if sig is not None:
                        rec=measure(cfg,'round2_bo',logfile=out/'raw_measurements.jsonl')
                        if rec['source'] is not None:assert sig==rec['source']
                    else:
                        rec={'phase':'round2_bo','config':cfg,'ms':None,'source':None,'error':'failed compilation'}
                    rec.update(info)
                    with trialfile.open('a') as f:print(json.dumps(rec),file=f,flush=True)
                    completedkeys.add(encode(cfg))
                    tasks.remove((cfg,info,task))
                if tasks:time.sleep(.05)
            now=rows(trialfile)
            valid=[r for r in now if r['ms']]
            summary={'completed':len(now),'valid':len(valid),'sources':len({r['source'] for r in now if r['source']}),'best_observed_ms':min((r['ms'] for r in valid),default=None),'time':time.strftime('%H:%M:%S')}
            (out/'status.json').write_text(json.dumps(summary,indent=2))
            print('STATUS',json.dumps(summary),flush=True)
    for name,digest in snapshot.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    print('EXPANSION_COMPLETE',flush=True)

if __name__=='__main__':run()
