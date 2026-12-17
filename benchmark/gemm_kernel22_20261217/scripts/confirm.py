from gemm_run import *
from statistics import median
if __name__=='__main__':
    h=records()
    candidates=[]
    # Include compiler defaults, the original file, and the best Bayesian candidate.
    cfg0=dict.fromkeys(base)
    bo_rows=[r for r in h if r['phase']=='bo' and r['ms']]
    source_groups=json.loads((root/'groups.json').read_text())
    ranked=sorted(bo_rows,key=lambda r:r['ms'])
    alternatives=[]
    binary_seen=set()
    for r in ranked:
        sig=source_groups[r['source']][0]
        if sig in binary_seen:continue
        binary_seen.add(sig)
        alternatives.append(r['config'])
    candidates=[cfg0,ranked[0]['config'],base]
    best_bo=ranked[0]
    (root/'best_search.json').write_text(json.dumps(best_bo,indent=2)+'\n')
    for i in range(7):
        order=list(range(len(candidates)))
        random.Random(285+i).shuffle(order)
        for j in order:
            measure(candidates[j],f'confirm-{j}',root/'confirm.jsonl')
    recs=list(map(json.loads,(root/'confirm.jsonl').read_text().splitlines()))
    for j in range(len(candidates)):
        a=[r['ms'] for r in recs if r['phase']==f'confirm-{j}']
        print('FINAL',j,'median',median(a),'times',a,flush=True)
