import os,json,re,time,subprocess,random,ast,hashlib,statistics
from pathlib import Path
root=Path(os.environ['G'])
out=root/'round2'
dest=Path('tilelang/cuda/compile_options/kernel.py')
original=(root/'kernel.orig').read_text()
assert dest.read_text()==original,'kernel.py changed during search'
previous=json.loads((root/'original.json').read_text())
best=json.loads((out/'best_config.json').read_text())
defaults=json.loads((root/'default.json').read_text())

def set_values(cfg):
    module=ast.parse(original)
    values=next(s.value for s in module.body if isinstance(s,ast.AnnAssign) and getattr(s.target,'id',None)=='KERNEL_VALUES')
    lines=original.splitlines(True)
    for k,v in reversed(list(zip(values.keys,values.values))):
        assert v.lineno==v.end_lineno
        i=v.lineno-1
        lines[i]=lines[i][:v.col_offset]+repr(cfg[k.value])+lines[i][v.end_col_offset:]
    dest.write_text(''.join(lines))

def do(cfg,label,i):
    set_values(cfg)
    start=time.time()
    run=subprocess.run(['python','examples/gemm/example_gemm.py'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240)
    (out/f'final_{label}_{i}.log').write_text(run.stdout)
    assert run.returncode==0,run.stdout[-2000:]
    matches=re.findall(r'tilelang Latency:\s*([0-9.eE+-]+)ms',run.stdout)
    assert len(matches)==1,run.stdout[-2000:]
    result={'config':cfg,'label':label,'repeat':i,'ms':float(matches[0]),'command':'python examples/gemm/example_gemm.py','wall_seconds':time.time()-start,'time':time.strftime('%Y-%m-%d %H:%M:%S %z')}
    with (out/'final_command.jsonl').open('a') as f:print(json.dumps(result),file=f,flush=True)
    print(label,i,result['ms'],round(result['wall_seconds'],1),flush=True)

if __name__=='__main__':
    try:
        for i in range(9):
            order=[('baseline',defaults),('best',best)]
            random.Random(i+2951).shuffle(order)
            for label,cfg in order:do(cfg,label,i)
    finally:
        if best==previous:dest.write_text(original)
        else:set_values(best)
    data=[json.loads(s) for s in (out/'final_command.jsonl').read_text().splitlines()]
    print({name:statistics.median(r['ms'] for r in data if r['label']==name) for name in ['baseline','best']},flush=True)
