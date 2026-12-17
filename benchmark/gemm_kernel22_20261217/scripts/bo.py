from prep import *
from multiprocessing import get_context
import numpy as np
from scipy.special import ndtr
from scipy.linalg import solve_triangular
from statistics import median
space['config_index_bitwidth']=[32,64,None]
effective=dict(base,enable_lower_ldgstg=False)
def encode(cfg):
    z=[]
    for name in key:
        v=cfg[name]
        if v is None and isinstance(base[name],bool):v=effective[name]
        z.append(space[name].index(v))
    return tuple(z)
def decode(x):
    return {k:space[k][i] for k,i in zip(key,x)}
def features(x,w):
    return np.concatenate([np.eye(len(space[k]))[x[:,i]] * math.sqrt(w[i]/2) for i,k in enumerate(key)],axis=1)
def kernel(X,Y):
    dsq=np.maximum(0, (X*X).sum(1)[:,None]+(Y*Y).sum(1)[None,:]-2*(X@Y.T))
    return .65*np.exp(-dsq)+.35*(1.-dsq/scale)
def propose(history,num,step):
    global scale
    rng=np.random.default_rng(48103+step)
    features_seen={encode(rec['config']) for rec in history}
    # Give parameters whose single changes affect generated code more prior weight.
    w=np.full(22,0.025)
    for rec in history:
        x=encode(rec['config'])
        if sum(i!=0 for i in x)==1 and rec['source']!=history[0]['source']:
            w[np.argmax(x)]=.29
    w[4]=.12
    w[[2,6,20]]=.55
    scale=w.sum()
    # Empirical noise from repeated timings of identical generated CUDA.
    same={}
    for rec in history:
        if rec['ms']: same.setdefault(rec['source'],[]).append(rec['ms'])
    fastest=min(median(a) for a in same.values())
    y=np.array([np.log(median(same[rec['source']])/fastest) if rec['ms'] else 1.05 for rec in history])
    y0=y.mean()
    ysd=max(.08,y.std())
    y=(y-y0)/ysd
    X=np.array([encode(rec['config']) for rec in history])
    n=8192
    pool=np.stack([rng.integers(len(space[k]),size=n) for k in key],axis=1)
    for j in [2,6,20]:pool[:n//2,j]=(rng.random(n//2)<.08)
    top=X[np.argsort(y)[:max(4,len(y)//4)]]
    near=top[rng.integers(len(top),size=n//3)]
    pool[:len(near)]=np.where(rng.random(near.shape)<.18,pool[:len(near)],near)
    candidates=np.array(sorted(set(map(tuple,pool))-features_seen))
    A=features(X,w)
    B=features(candidates,w)
    posterior=kernel(A,A)+np.eye(len(A))*.006
    chol=np.linalg.cholesky(posterior)
    proj=solve_triangular(chol,kernel(A,B),lower=True)
    mu=solve_triangular(chol,y,lower=True) @ proj
    var=1-np.sum(proj**2,axis=0)
    directions=[]
    inds=[]
    for _ in range(num):
        sd=np.sqrt(np.maximum(var,1.e-10))
        improvement=y.min()-mu-.003
        z=improvement/sd
        ei=improvement*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        ei[inds]=-1.
        i=int(ei.argmax())
        inds.append(i)
        cov=kernel(B[i:i+1],B).ravel()-proj[:,i]@proj
        for d in directions:cov-=d[i]*d
        d=cov/np.sqrt(.006+var[i])
        var-=d*d
        directions.append(d)
    return [decode(candidates[i]) for i in inds]
def run():
    from gemm_run import measure
    num=8
    with get_context('spawn').Pool(num) as pool:
        for step in range(12):
            h=records()
            if sum(x['phase']=='bo' for x in h)>=num*(step+1):continue
            batch=propose(h,num,step)
            print('BATCH',step+1,len(h),'distinct',len({r['source'] for r in h if r['ms']}),flush=True)
            pending=[(cfg,pool.apply_async(precompile,(cfg,))) for cfg in batch]
            while pending:
                for cfg,task in list(pending):
                    if task.ready():
                        sig=task.get()
                        if sig is not None:
                            rec=measure(cfg,'bo')
                            assert rec['source']==sig,(sig,rec)
                        else:
                            rec={'config':cfg,'phase':'bo','ms':None,'source':None,'error':'failed compilation'}
                            with open(datalog,'a') as f:print(json.dumps(rec),file=f)
                        pending.remove((cfg,task))
                if pending:time.sleep(.1)
if __name__=='__main__':run()
