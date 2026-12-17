from gemm_run import *
from statistics import median
out=root/'round2'
if __name__=='__main__':
    rr=[json.loads(s) for s in (out/'trials.jsonl').read_text().splitlines()]
    assert len(rr)==2048
    groups=json.loads((out/'groups.json').read_text())
    summaries=json.loads((out/'source_summary.json').read_text())
    valid=[r for r in rr if r['ms']]
    shortest=min(s['median_ms'] for s in summaries)
    def equivalent_key(src):
        group=groups[src]
        assert group['launch_constant_ints']
        return (group['instructions_sha256_prefix'],group['resources'],json.dumps(group['launch_constant_ints']))
    # Include the broad search's fastest observed configuration and each new
    # instruction group within 10% of the fastest source-group median.
    fastest=min(valid,key=lambda r:r['ms'])
    (out/'best_observed.json').write_text(json.dumps(fastest,indent=2))
    candidates={'baseline':dict.fromkeys(base),'previous_best':base,'expanded_candidate':fastest['config']}
    seen={equivalent_key(fingerprint(make(cfg))) for cfg in candidates.values()}
    for s in summaries:
        if s['median_ms']>shortest*1.10:continue
        sig=equivalent_key(s['source'])
        if sig not in seen:
            candidates['new_group_'+str(len(candidates))]=s['config']
            seen.add(sig)
    (out/'confirmation_configs.json').write_text(json.dumps(candidates,indent=2))
    for i in range(9):
        names=list(candidates)
        random.Random(9817+i).shuffle(names)
        for name in names:
            measure(candidates[name],'confirm_'+name,logfile=out/'confirm.jsonl')
    data=[json.loads(s) for s in (out/'confirm.jsonl').read_text().splitlines()]
    summary={name:{'median_ms':median(r['ms'] for r in data if r['phase']=='confirm_'+name),'runs_ms':[r['ms'] for r in data if r['phase']=='confirm_'+name],'config':cfg,'source':fingerprint(make(cfg))} for name,cfg in candidates.items()}
    (out/'confirmation_summary.json').write_text(json.dumps(summary,indent=2))
    fastest_name=min(summary,key=lambda k:summary[k]['median_ms'])
    # Equal generated instructions and equal launch resources are resolved in
    # favor of the retained previous configuration. The report records this.
    prev_instr=equivalent_key(summary['previous_best']['source'])
    faster_alternatives=[name for name in summary if name!='baseline' and equivalent_key(summary[name]['source'])!=prev_instr and summary[name]['median_ms']<summary['previous_best']['median_ms']]
    selected=min(faster_alternatives,key=lambda name:summary[name]['median_ms']) if faster_alternatives else 'previous_best'
    choice={'selected':selected,'config':candidates[selected],'lowest_confirmation_median_name':fastest_name,'selection_policy':'Retain the previous configuration when the faster observed candidate shares identical instructions and launch resources. Select a different instruction group when its nine-run confirmation median improves on the previous configuration. Finite-run medians are subject to timing noise.'}
    (out/'selection.json').write_text(json.dumps(choice,indent=2))
    (out/'best_config.json').write_text(json.dumps(choice['config'],indent=2))
    print(json.dumps({'summary':summary,'selection':choice},indent=2),flush=True)
