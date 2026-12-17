import bo, inspect
from prep import *
from multiprocessing import get_context
if __name__=='__main__':
    from gemm_run import measure
    code=inspect.getsource(bo.propose)
    code=code.replace('    candidates=np.array', '''    pool[:,2]=1
    pool[:,6]=pool[:,20]=0
    candidates=np.array''').replace('        i=int(ei.argmax())','''        for j in inds:
            ei[(candidates[:,[4,8,18]]==candidates[j,[4,8,18]]).all(axis=1)]=-1.
        for j in X[(X[:,2]==1)&(X[:,6]==0)]:
            ei[(candidates[:,[4,8,18]]==j[[4,8,18]]).all(axis=1)]=-1.
        i=int(ei.argmax())''')
    exec(code,bo.__dict__)
    batch=bo.propose(records(),9,12)
    print('batch',[[cfg[key[j]] for j in (2,4,8,18)] for cfg in batch])
    with get_context('spawn').Pool(9) as pool:
        jobs=[pool.apply_async(precompile,(cfg,)) for cfg in batch]
        for cfg,job in zip(batch,jobs):
            sig=job.get()
            if sig is not None:
                r=measure(cfg,'bo-extra')
                assert r['source']==sig
            else:
                with open(datalog,'a') as f: print(json.dumps({'phase':'bo-extra','ms':None,'config':cfg,'source':None,'error':'compile'}),file=f)
