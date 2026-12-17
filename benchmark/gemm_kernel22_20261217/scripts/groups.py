from pathlib import Path
import os, re, hashlib, subprocess, json, statistics
p=Path(os.environ['G'])
def h(data):return hashlib.sha256(data).hexdigest()[:16]
seen={}
bins={file:file.read_bytes() for file in p.glob('cache/*/cuda-binaries/*/*.cubin')}
for file in p.glob('cache/*/*/kernels/*/device_kernel.cu'):
    src=h(file.read_bytes())
    if src in seen:continue
    so=(file.parent/'executable.so').read_bytes()
    for f,b in bins.items():
        if b in so:
            line=next(x for x in subprocess.check_output(['readelf','-SW',f],stderr=subprocess.DEVNULL,text=True).splitlines() if '.text.matmul_kernel ' in x)
            offset,length=[int(x,16) for x in line.split('PROGBITS')[1].split()[1:3]]
            seen[src]=[h(b[offset:offset+length]),length]
            break
rows=list(map(json.loads,(p/'trials.jsonl').read_text().splitlines()))
print(len(rows),'configurations',sum(r['ms'] is not None for r in rows),'valid')
for sig in set(r['source'] for r in rows):
    times=[r['ms'] for r in rows if r['source']==sig and r['ms']]
    print(sig,seen.get(sig),len(times),[round(fn(times)*1000,4) for fn in (min,statistics.median,max)] if times else '-')
(p/'groups.json').write_text(json.dumps(seen,indent=2))
