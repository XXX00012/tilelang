from pathlib import Path
import json,collections,statistics,time
p=Path('/tmp/gemm22.m8jIGCXh')
r=[json.loads(s) for s in (p/'round2/trials.jsonl').read_text().splitlines()]
print(time.strftime('%H:%M:%S'),'new',len(r),'total',len(r)+137,'valid',sum(bool(x['ms']) for x in r),'errors',dict(collections.Counter(x.get('error') for x in r if not x['ms'])))
groups=collections.defaultdict(list)
for x in r:
 if x['ms']:groups[x['source']].append(x['ms'])
for src,a in sorted(groups.items(),key=lambda kv:statistics.median(kv[1])):
 print(src,len(a),*[round(f(a)*1000,4) for f in (min,statistics.median,max)])
print('strata',sorted(collections.Counter(x['stratum'] for x in r).items()))
