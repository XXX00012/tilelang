from expand import *

def run_async():
    from gemm_run import measure
    meta=json.loads((out/'metadata.json').read_text())
    meta.update(compile_workers=24,scheduler='asynchronous CPU precompilation with serialized GPU validation and CUPTI timing',pending_limit=80,pending_acquisition='Kriging believer predictions are used only for pending acquisition points, never recorded as measured observations',async_started=time.strftime('%Y-%m-%d %H:%M:%S %z'))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    snapshot=meta['source_sha256']
    old=rows(trialfile)
    completed={encode(r['config']) for r in old}
    assert len(completed)==len(old)
    proposal_files=sorted(out.glob('batch_*.json'))
    scheduled={}
    for file in proposal_files:
        for cfg,info in json.loads(file.read_text()):
            code=encode(cfg)
            assert code not in scheduled
            scheduled[code]=(cfg,info)
    assert completed<=scheduled.keys()
    step=len(proposal_files)
    written=len(old)
    with get_context('spawn').Pool(24) as pool:
        pending=[]
        def submit(cfg,info):
            pending.append((cfg,info,pool.apply_async(precompile,(cfg,))))
        for code,(cfg,info) in scheduled.items():
            if code not in completed:submit(cfg,info)
        while len(completed)<2048:
            if len(pending)<48 and step<64:
                observed=history()
                fantasies=[]
                for i,(cfg,info,task) in enumerate(pending):
                    fantasies.append({'phase':'pending_fantasy','config':cfg,'ms':math.exp(info['predicted_log_ms']),'source':f'pending_{i}'})
                t=time.time()
                batch=propose(observed+fantasies,step)
                for cfg,info in batch:
                    info.update(pending_predictions=len(fantasies),observed_training_pool=len(observed))
                    code=encode(cfg)
                    assert code not in scheduled
                    scheduled[code]=(cfg,info)
                tmp=out/f'batch_{step:03d}.tmp'
                tmp.write_text(json.dumps(batch,indent=2))
                tmp.replace(out/f'batch_{step:03d}.json')
                for cfg,info in batch:submit(cfg,info)
                print('ASYNC_PROPOSE',step,'pending',len(pending),'observed',len(observed),'seconds',round(time.time()-t,2),flush=True)
                step+=1
            made_progress=False
            # Drain finished compiler jobs in submission order. GPU work stays
            # entirely in this parent process.
            for cfg,info,task in list(pending):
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
                completed.add(encode(cfg))
                pending.remove((cfg,info,task))
                made_progress=True
                # Resume proposal generation before the compile queue empties.
                if len(pending)<48 and step<64:break
            if len(completed)>=written+16 or not pending:
                now=rows(trialfile)
                valid=[r for r in now if r['ms']]
                summary={'completed':len(now),'valid':len(valid),'sources':len({r['source'] for r in now if r['source']}),'best_observed_ms':min((r['ms'] for r in valid),default=None),'proposed':len(scheduled),'pending':len(pending),'time':time.strftime('%H:%M:%S')}
                (out/'status.json').write_text(json.dumps(summary,indent=2))
                print('STATUS',json.dumps(summary),flush=True)
                written=len(completed)
            if not made_progress:time.sleep(.05)
            assert pending or step<64 or len(completed)==2048
    for name,digest in snapshot.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    assert len(rows(trialfile))==2048
    print('EXPANSION_COMPLETE',flush=True)

if __name__=='__main__':run_async()
