"""Measure explicit 17-value candidates with five CUPTI runs each."""
import json, random, os
from statistics import mean, stdev
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from assemble import DIR, assemble
from measure import prepare, Variant, warm, time_batch, gpu_status, torch

def main():
    pool=[json.loads(x) for x in (DIR/"pool.jsonl").read_text().splitlines() if "sha" in json.loads(x)]
    assert pool and all(all(v is not None for v in r["config"].values()) for r in pool)
    a,b,ref,flush=prepare()
    base=Variant(pool[0],a,b)
    torch.testing.assert_close(base.out,ref,rtol=.01,atol=.01)
    rng=random.Random(91718)
    with ThreadPoolExecutor(4) as ex, (DIR/"measured.jsonl").open("w") as out:
      for batch in range(0,len(pool),32):
        rows=pool[batch:batch+32]
        blobs=list(ex.map(lambda d:assemble(d["config"]),rows))
        runners=[Variant(d,a,b,blob) for d,blob in zip(rows,blobs)]
        for v in runners: assert torch.equal(v.out,base.out)
        warm(base,flush)
        results=time_batch([base,*runners],flush,1,rng)
        baseline=mean(results[0])
        for j,(d,s) in enumerate(zip([pool[0],*rows],results)):
          rec=dict(d,control=j==0,batch=batch//32,us=s,mean_us=mean(s),sd_us=stdev(s),
                   relative=mean(s)/baseline,repeat=1,correct=True)
          print(json.dumps(rec),file=out,flush=True)
        print(batch+len(rows),round(baseline,4),flush=True)
        for v in runners:v.close()
    base.close()

if __name__=="__main__":main()
