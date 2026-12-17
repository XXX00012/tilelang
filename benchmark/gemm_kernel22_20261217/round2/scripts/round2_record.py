import json,statistics,collections,hashlib,shutil,time,os
from pathlib import Path
repo=Path.cwd()
p=Path(os.environ['G'])
src=p/'round2'
dest=repo/'benchmark/gemm_kernel22_20261217'
new=dest/'round2'
new.mkdir(exist_ok=True)

def readj(path):return json.loads(path.read_text())
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
prior=rows(p/'trials.jsonl')
expanded=rows(src/'trials.jsonl')
allrows=prior+expanded
assert len(expanded)==2048
assert len({json.dumps(r['config'],sort_keys=True) for r in allrows})==len(allrows)
measurements=rows(src/'final_command.jsonl')
assert len(measurements)==18
baseline=[r['ms'] for r in measurements if r['label']=='baseline']
best=[r['ms'] for r in measurements if r['label']=='best']
assert len(baseline)==len(best)==9
bm=statistics.median(baseline)
om=statistics.median(best)
choice=readj(src/'selection.json')
metadata=readj(src/'metadata.json')
oldmeta=readj(dest/'metadata.json')
for name,digest in oldmeta['source_sha256'].items():
 assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest,name
bestcfg=choice['config']
orig=readj(p/'original.json')
if bestcfg==orig:assert (repo/'tilelang/cuda/compile_options/kernel.py').read_text()==(p/'kernel.orig').read_text()
groups=readj(src/'groups.json')
valid=[r for r in allrows if r['ms']]
invalid_compile=[r for r in allrows if r.get('error')=='failed compilation' or (not r['ms'] and not r['source'])]
invalid_output=[r for r in allrows if r.get('error')=='output_mismatch']
codegroups={r['source'] for r in valid}
instrgroups={groups[s]['instructions_sha256_prefix'] for s in codegroups}
coverage={k:dict(collections.Counter(json.dumps(r['config'][k],ensure_ascii=False) for r in allrows)) for k in bestcfg}
strata=dict(sorted(collections.Counter(str(r['stratum']) for r in expanded).items(),key=lambda kv:int(kv[0])))
result={'date':time.strftime('%Y-%m-%d'),'command':'python examples/gemm/example_gemm.py','gpu':oldmeta['gpu'],'baseline_ms':bm,'best_ms':om,'baseline_us':bm*1000,'best_us':om*1000,'latency_reduction_percent':(1-om/bm)*100,'speedup':bm/om,'statistic':'median of 9 independent original-command runs per configuration, interleaved in reproducible randomized order','baseline_runs_ms':baseline,'best_runs_ms':best,'baseline_config':readj(p/'default.json'),'best_config':bestcfg,'previous_round_baseline_ms':readj(dest/('round1_result.json' if (dest/'round1_result.json').exists() else 'result.json'))['baseline_ms'],'previous_round_best_ms':readj(dest/('round1_result.json' if (dest/'round1_result.json').exists() else 'result.json'))['best_ms'],'previous_config_retained':bestcfg==orig,'search':{'previous_unique_configurations':len(prior),'added_unique_configurations':len(expanded),'total_unique_configurations':len(allrows),'added_bayesian_configurations':len(expanded),'valid_configurations':len(valid),'compile_failures':len(invalid_compile),'output_mismatches':len(invalid_output),'valid_cuda_source_variants':len(codegroups),'valid_instruction_variants':len(instrgroups),'all_cuda_source_variants':len(groups),'algorithm':metadata['algorithm'],'scheduler':metadata['scheduler'],'parameter_coverage':coverage,'stratum_coverage':strata},'selection':choice,'limitations':['有限搜索无法保证全局最优。','小幅计时差异可能来自运行波动。','仅搜索 KERNEL_VALUES 的 22 项，保留原有 GEMM、PTXAS_VALUES 和 TIR_VALUES。','候选对固定随机 FP16 输入进行输出比对，该筛选不证明所有输入正确。'],'finished':time.strftime('%Y-%m-%d %H:%M:%S %z')}
# Preserve the complete first-round report before replacing the top-level summary.
for name in ['result.json','metadata.json','README.md']:
 backup=dest/('round1_'+name)
 if not backup.exists():shutil.copy2(dest/name,backup)
for file in src.iterdir():
 if file.is_file():shutil.copy2(file,new/file.name)
for file in p.glob('round2*.py'):shutil.copy2(file,new/'scripts'/file.name)
for file in [p/'expand.py',p/'expand_async.py']:shutil.copy2(file,new/'scripts'/file.name)
for file in [p/'prep.py',p/'gemm_run.py']:shutil.copy2(file,new/'scripts'/file.name)
dump(new/'result.json',result)
dump(new/'best_config.json',bestcfg)
dump(new/'baseline_config.json',result['baseline_config'])
dump(dest/'result.json',result)
dump(dest/'best_config.json',bestcfg)
dump(new/'coverage.json',{'parameters':coverage,'strata':strata})
metadata.update(finished=result['finished'],total_unique_configurations=len(allrows),final_command_runs=18,final_command_disable_cache=True,unchanged_sources_verified=oldmeta['source_sha256'])
dump(new/'metadata.json',metadata)
dump(dest/'metadata.json',dict(oldmeta,expanded_search_metadata='round2/metadata.json',latest_summary='result.json',search=dict(result['search'],space=metadata['space'])))
# Keep both chronological trial files and provide a combined file.
with (dest/'all_trials.jsonl').open('w') as f:
 for r in allrows:print(json.dumps(r),file=f)
configtext='\n'.join('    '+repr(k)+': '+repr(v)+',' for k,v in bestcfg.items())
keep='沿用上一轮的 22 项配置。扩展候选与它生成相同的 GPU 指令，寄存器用量和启动资源也一致，复测未建立新的性能优势。' if bestcfg==orig else '已将本轮选出的完整 22 项配置写入 kernel.py。'
readme=f'''# GEMM 的 22 项 kernel 参数扩大搜索结果

{result['finished']}，在物理 GPU 3 的 NVIDIA GeForce RTX 4090 上完成。

## 最终耗时

执行 `python examples/gemm/example_gemm.py`。baseline 与最终配置交替各运行 9 个独立 Python 进程，均采用原例子的 CUPTI 计时，以下为中位数。

| 配置 | 耗时 ms | 耗时 µs |
| --- | --- | --- |
| 编译器默认 baseline | {bm:.12f} | {bm*1000:.6f} |
| 本轮最佳候选（沿用上一轮） | {om:.12f} | {om*1000:.6f} |

耗时{'降低' if result['latency_reduction_percent']>=0 else '增加'} **{abs(result['latency_reduction_percent']):.4f}%**，加速比 **{result['speedup']:.6f}×**。差异处于本次运行波动范围内，未发现可确认的实质提升。

{keep}

## 扩大搜索的范围

- 第一轮评估 137 组。本轮新增 **2,048 组贝叶斯候选**，累计 **{len(allrows):,} 组不同的完整 22 参数配置**。
- 累计 {len(valid):,} 组通过编译和输出比对，{len(invalid_compile)} 组编译失败，{len(invalid_output)} 组输出错误。失败配置均被排除。
- 使用类别高斯过程代理模型、期望改进和 GP-UCB。按异步拷贝、向量化和线程同步的 16 种组合设置探索配额，后半轮增加对低耗时区域的采样。
- 采用异步 CPU 编译队列，最多 24 个编译进程。GPU 输出比对与 CUPTI 计时始终串行。尚未完成的候选仅在选点时使用预测值，预测值没有写入实测记录。
- 22 项均参与组合搜索，具体候选取值完整记录于 metadata.json。18 项布尔参数各有两个选择，另有自动 warp specialization、layout cost model、shared memory merge 和索引位宽的类别选择。baseline 的全部 22 项设为 `None`，由底层 pass 和目标设备采用自身默认值。
- 通过的候选共生成 {len(codegroups)} 种 CUDA 源码、{len(instrgroups)} 种 GPU 指令段。多组参数配置会生成相同代码。RTX 4090 的架构不启用 Hopper warp specialization 和 WGMMA 路径，此 GEMM 也没有触发全部 reduction 选项。
- 仅搜索这 22 项。GEMM 形状、tile、128 线程、3 级流水线、`PTXAS_VALUES`、`TIR_VALUES` 和原例子保持不变。

## 结果边界

有限搜索不能保证全局最优。这次扩大搜索仍未找到可确认优于上一轮的配置。单次最小值不作为最终性能结论，最终数据采用双方交替复跑 9 次的中位数。

候选输出与原配置对相同的固定随机 FP16 输入逐元素比较。关闭线程同步的候选最多重复比较三次。该筛选不能证明所有输入正确。没有运行项目测试套件或其他算例。

编译并发调整时保留了已完成的记录。第一次停止恰逢 CUPTI 退出，进程崩溃，未完成的观测已丢弃并重新评估。其后在批次之间切换到异步编译队列，GPU 复测使用新进程完成。

## 保存的 22 项配置

最终 `tilelang/cuda/compile_options/kernel.py` 已保留以下值。完整 JSON 同时保存于 `best_config.json` 与 `round2/best_config.json`。

```python
KERNEL_VALUES = {{
{configtext}
}}
```

## 数据文件

- `result.json` 与 `round2/result.json` 保存最新汇总。
- `all_trials.jsonl` 保存累计 {len(allrows):,} 组记录。
- `trials.jsonl` 保留第一轮 137 组，`round2/trials.jsonl` 保存本轮 2,048 组。
- `round2/final_command.jsonl` 与 `round2/final_*.log` 保存最终 18 次原命令结果。
- `round2/confirm.jsonl` 保存原 baseline、上一轮配置与扩展候选的交替确认。
- `round2/coverage.json` 保存每个参数及 16 个探索分组的实际覆盖数。
- `round2/groups.json` 与 `round2/source_summary.json` 保存 CUDA 源码、GPU 指令与寄存器和启动资源的对应关系。
- `round2/batch_*.json` 保存各批贝叶斯选点及采集方式。
- `round2/scripts/` 保存搜索、确认、原命令复测和汇总脚本。
- `round1_result.json`、`round1_metadata.json` 与 `round1_README.md` 保留第一轮汇总。

所有有效测量使用相同工具链和 GPU。环境继续采用 CUDA 13.0、仓库根目录的 `PYTHONPATH`，以及系统 `libstdc++.so.6` 的 `LD_PRELOAD`。最后 18 次原命令运行均关闭 TileLang 编译缓存。完整环境见 `metadata.json`。
'''
(dest/'README.md').write_text(readme)
(new/'README.md').write_text(readme)
print(json.dumps({k:result[k] for k in ['baseline_ms','best_ms','latency_reduction_percent','previous_config_retained']},ensure_ascii=False,indent=2))
print('Search counts',result['search']['total_unique_configurations'],len(valid),len(invalid_compile),len(invalid_output))
print('Saved',new)
