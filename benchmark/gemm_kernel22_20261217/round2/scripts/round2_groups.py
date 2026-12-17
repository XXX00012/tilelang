from pathlib import Path
import os,re,hashlib,subprocess,json,collections,statistics
p=Path(os.environ['G'])
output=p/'round2'
def h(data):return hashlib.sha256(data).hexdigest()[:16]
seen={}
bins={file:file.read_bytes() for file in p.glob('cache/*/cuda-binaries/*/*.cubin')}
info={}
for f,b in bins.items():
 text=subprocess.check_output(['readelf','-SW',str(f)],stderr=subprocess.DEVNULL,text=True)
 lines=[x for x in text.splitlines() if '.text.matmul_kernel ' in x]
 if not lines:continue
 line=lines[0]
 offset,length=[int(x,16) for x in line.split('PROGBITS')[1].split()[1:3]]
 resource=subprocess.check_output(['/usr/local/cuda-13.0/bin/cuobjdump','--dump-resource-usage',str(f)],text=True)
 info[f]={'instructions_sha256_prefix':h(b[offset:offset+length]),'instruction_bytes':length,'cubin_path':str(f),'resources':' '.join(resource.split())}
for file in p.glob('cache/*/*/kernels/*/manifest.json'):
 try:manifest=json.loads(file.read_text())
 except (ValueError,OSError):continue
 src=manifest['files']['device_kernel.cu']['sha256'][:16]
 if src in seen:continue
 so=(file.parent/'executable.so').read_bytes()
 for f,b in bins.items():
  if b in so:
   host=(file.parent/'host_kernel.cu').read_text()
   assignments=re.findall(r'\[(\d+)\]\.v_int64\)\s*=\s*([^;]+);',host)
   launch=[]
   for idx,rhs in assignments:
    rhs=re.sub(r'int(?:32|64)_t|[()\s]','',rhs)
    if rhs.lstrip('-').isdigit():launch.append([int(idx),int(rhs)])
   seen[src]=dict(info.get(f,{'cubin_path':str(f)}),host_source=manifest['files']['host_kernel.cu']['sha256'][:16],launch_constant_ints=launch)
   break
rows=[]
for path in [p/'trials.jsonl',output/'trials.jsonl']:
 rows.extend(json.loads(s) for s in path.read_text().splitlines())
sg=collections.defaultdict(list)
for r in rows:
 if r['ms']:sg[r['source']].append(r)
summary=[]
for src,rr in sg.items():
 a=[r['ms'] for r in rr]
 summary.append({'source':src,**seen.get(src,{}),'measurements':len(rr),'median_ms':statistics.median(a),'minimum_ms':min(a),'config':min(rr,key=lambda r:r['ms'])['config']})
summary.sort(key=lambda r:r['median_ms'])
(output/'groups.json').write_text(json.dumps(seen,indent=2))
(output/'source_summary.json').write_text(json.dumps(summary,indent=2))
print('all',len(rows),'valid',sum(bool(r['ms']) for r in rows),'sources',len(seen),'valid_sources',len(sg),'valid_instruction_groups',len({seen[src]['instructions_sha256_prefix'] for src in sg if src in seen}))
for row in summary:print(row['source'],row.get('instructions_sha256_prefix'),row['measurements'],row['median_ms'],row['minimum_ms'])
