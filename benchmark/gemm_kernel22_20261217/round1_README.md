# GEMM 的 22 项 kernel 参数调优记录

2026 年 12 月 17 日，在物理 GPU 3 的 NVIDIA GeForce RTX 4090 上完成。

## 最终耗时

执行 `python examples/gemm/example_gemm.py`，采用原例子的 CUPTI 计时。两个配置交替各运行 7 个独立 Python 进程，以下为中位数。

| 配置 | 耗时 ms | 耗时 µs |
| --- | --- | --- |
| 编译器默认 baseline | 0.029694486014 | 29.694486 |
| 本次搜索的最佳配置 | 0.029657112628 | 29.657113 |

耗时降低 **0.1259%**，加速比 **1.001260×**。差异很小，性能基本持平，无法据此声称有实质提升。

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
KERNEL_VALUES = {
    "disable_warp_specialized": False,
    "enable_auto_warp_specialization": None,
    "use_async_copy": True,
    "layout_cost_model": None,
    "enable_async_copy": True,
    "disable_wgmma": False,
    "disable_vectorize": False,
    "disable_vectorize_256": False,
    "enable_lower_ldgstg": True,
    "enable_lower_ldgstg_predicated": False,
    "enable_fp32x2_reduction": True,
    "reducer_force_baseline": False,
    "enable_aggressive_shared_memory_merge": False,
    "disable_shared_memory_reuse": False,
    "merge_static_smem": None,
    "storage_rewrite_detect_inplace": False,
    "disable_loop_unswitching": False,
    "loop_unswitching_allow_non_trivial_else": False,
    "config_index_bitwidth": 32,
    "disable_shuffle_elect": False,
    "disable_thread_storage_sync": False,
    "disable_safe_memory_legalize": False,
}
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
- `scripts/` 保存执行搜索和汇总时使用的脚本。`G` 指向本次运行目录 `/tmp/gemm22.m8jIGCXh`，执行时的工作目录为仓库根目录。

运行环境固定为 CUDA 13.0，并通过 `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` 解决当前 Conda 环境的 C++ 运行库版本冲突。完整环境见 `metadata.json`。所有有效 baseline、候选和最终复测使用相同环境。
