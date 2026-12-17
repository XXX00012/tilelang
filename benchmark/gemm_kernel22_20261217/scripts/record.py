import os,json,statistics as st,hashlib,shutil,ast,math
from pathlib import Path
from importlib.metadata import version
p=Path(os.environ['G'])
out=Path('benchmark/gemm_kernel22_20261217')
rows=list(map(json.loads,(p/'final_command.jsonl').read_text().splitlines()))
assert len(rows)==14
base=[r['ms'] for r in rows if r['label']=='baseline']
best=[r['ms'] for r in rows if r['label']=='best']
b,t=st.median(base),st.median(best)
assert len(base)==len(best)==7
assert t<=b
cfg=json.loads((p/'original.json').read_text())
assert Path('tilelang/cuda/compile_options/kernel.py').read_text()==(p/'kernel.orig').read_text()
data=list(json.loads((p/'trials.jsonl').read_text().splitlines()[0])['config'])
assert set(cfg)==set(data)
search=json.loads((p/'best_search.json').read_text())
summary={
    'baseline_ms':b,'best_ms':t,'baseline_us':b*1000,'best_us':t*1000,
    'latency_reduction_percent':(b-t)/b*100,'speedup':b/t,
    'statistic':'median of 7 independent invocations per configuration, interleaved in seeded random order',
    'command':'python examples/gemm/example_gemm.py',
    'measurement_backend':'cupti','baseline_runs_ms':base,'best_runs_ms':best,
    'baseline_initial_ms':0.029666819397993413,'original_file_initial_ms':0.029716280936454478,
    'baseline_config':dict.fromkeys(cfg),'best_config':cfg,
    'best_bayesian_config':search['config'],
    'best_bayesian_search_sample_ms':search['ms'],
    'best_bayesian_confirmation_ms':st.median(r['ms'] for r in map(json.loads,(p/'confirm.jsonl').read_text().splitlines()) if r['phase']=='confirm-1'),
    'best_source_sha256_prefix':'5b9afbd631518683',
    'best_bayesian_source_sha256_prefix':'04f4621fe391b4be',
    'baseline_machine_code_sha256_prefix':'79ba220fd930903e',
    'best_machine_code_sha256_prefix':'eceec7ae0d781d1e',
    'best_bayesian_machine_code_sha256_prefix':'eceec7ae0d781d1e',
    'selection_policy':'The original configuration has the smallest search observation and the lowest confirmation median. Its GPU instruction bytes match the best Bayesian candidate exactly. Keep its 22 values as the simplest measured tied best.',
    'conclusion':'Essentially tied with compiler defaults. The observed sub-percent difference is too small to claim a meaningful speedup. This finite Bayesian search does not prove global optimality.',
    'search_configs':137,'bayesian_configs':105,'valid_configs':133,
    'torch_version':version('torch'),
}
(out/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
for name in ['final_command.jsonl','final_command.log']:
    shutil.copy2(p/name,out/name)
for file in p.glob('final_*.log'):
    if file.name!='final_command.log':shutil.copy2(file,out/'logs'/file.name)
met=json.loads((out/'metadata.json').read_text())
for f,h in met['source_sha256'].items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    if f.startswith('examples/'):shutil.copy2(f,out/'example_gemm.py')
with open(out/'README.md','w') as f:
    f.write(f"""# GEMM 的 22 项 kernel 参数调优记录

2026 年 12 月 17 日，在物理 GPU 3 的 NVIDIA GeForce RTX 4090 上完成。

## 最终耗时

执行 `python examples/gemm/example_gemm.py`，采用原例子的 CUPTI 计时。两个配置交替各运行 7 个独立 Python 进程，以下为中位数。

| 配置 | 耗时 ms | 耗时 µs |
| --- | --- | --- |
| 编译器默认 baseline | {b:.12f} | {b*1000:.6f} |
| 本次搜索的最佳配置 | {t:.12f} | {t*1000:.6f} |

耗时降低 **{(b-t)/b*100:.4f}%**，加速比 **{b/t:.6f}×**。差异很小，性能基本持平，无法据此声称有实质提升。

首次正式 baseline 的原命令输出为 0.029666819397993413 ms。最终比较采用双方复跑的中位数，全部单次数据见 `final_command.jsonl`。

## 默认值与最佳配置的选择

- baseline 将 `kernel.py` 的 22 项全部设为 `None`，由当前编译器和目标设备采用自身默认值。
- 开始时文件中的 `enable_lower_ldgstg=True` 覆盖了底层 pass 的默认值 `False`。原文件配置的首次耗时为 0.029716280936454478 ms，单独留档。
- `PTXAS_VALUES`、`TIR_VALUES`、GEMM 的形状、tile 大小、线程数和流水线级数保持工作区原样。这份 baseline 仅针对上述 22 项。
- 最快贝叶斯候选与原文件配置生成的 GPU 指令完全相同，指令段摘要均为 `eceec7ae0d781d1e`。原文件配置的搜索最低观测值和交替确认中位数都更低，因此保留它的 22 项作为并列最优。
- 最终 `tilelang/cuda/compile_options/kernel.py` 保留该配置，内容与任务开始时一致。
- 搜索只覆盖有限数量的组合，不保证全局最优。小幅计时差异可能来自运行波动。

## 搜索过程

使用高斯过程代理模型与期望改进采集函数，分批选择候选。搜索空间包括 18 个布尔参数、自动 warp specialization 的 `None/role_based`、layout cost model 的 `None/register-count/io-aware`、shared memory merge 的 `None/False/True`，以及索引位宽的 `None/32/64`。布尔参数可取 `False/True`，全部为 `None` 的默认配置也纳入了初始采样。

共评估 **137 个不同的 22 项配置**，其中 32 组为默认、单参数和初始组合，**105 组由贝叶斯算法选取**。133 组通过编译和输出比对，2 组编译失败，2 组输出不一致。失败配置未参与最优选择。

候选均编译相同的 `matmul`，调用相同的 `get_profiler().do_bench(backend="cupti")`。对相同随机 FP16 输入，将输出与原配置逐元素比较，以排除明显错误。该比对仅用于本次候选筛选，不能证明所有输入都正确。没有运行项目测试套件。

## 保存的 22 项最佳配置

`best_config.json` 包含完整值。Python 对应如下。

```python
KERNEL_VALUES = {{
""")
    for k,v in cfg.items():f.write(f'    "{k}": {v!r},\n')
    f.write(f"""\x7d
```

## 文件

- `result.json` 保存最终耗时、提升比例、22 项最佳配置和贝叶斯候选。
- `baseline_config.json` 与 `best_config.json` 保存可直接读取的配置。
- `best_bayesian_candidate.json` 保存贝叶斯搜索选出的最快候选，`best_search.json` 包含该次观测。
- `trials.jsonl` 保存完整 137 组搜索记录。运行失败时保留原因。
- `confirm.jsonl` 保存相同进程中交替确认的计时。
- `final_command.jsonl` 与 `logs/final_*.log` 保存最终 14 次原命令的完整结果。
- `metadata.json` 保存 GPU、工具链、环境、搜索空间及源码摘要。
- `kernel.orig`、`ptxas.py`、`tir.py`、`example_gemm.py` 保存本次源码快照。
- `scripts/` 保存执行搜索和汇总时使用的脚本。`G` 指向本次运行目录 `{p}`，执行时的工作目录为仓库根目录。

运行环境固定为 CUDA 13.0，并通过 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` 解决当前 Conda 环境的 C++ 运行库版本冲突。完整环境见 `metadata.json`。所有有效 baseline、候选和最终复测使用相同环境。
""")
print(json.dumps({k:summary[k] for k in ['baseline_ms','best_ms','latency_reduction_percent','speedup']},indent=2))
print('verified',out)
