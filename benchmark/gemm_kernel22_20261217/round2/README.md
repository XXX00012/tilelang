# GEMM 的 22 项 kernel 参数扩大搜索结果

2026-12-17 18:48:31 +0800，在物理 GPU 3 的 NVIDIA GeForce RTX 4090 上完成。

## 最终耗时

执行 `python examples/gemm/example_gemm.py`。baseline 与最终配置交替各运行 9 个独立 Python 进程，均采用原例子的 CUPTI 计时，以下为中位数。

| 配置 | 耗时 ms | 耗时 µs |
| --- | --- | --- |
| 编译器默认 baseline | 0.029748681507 | 29.748682 |
| 本轮最佳候选（沿用上一轮） | 0.029794724014 | 29.794724 |

耗时增加 **0.1548%**，加速比 **0.998455×**。差异处于本次运行波动范围内，未发现可确认的实质提升。

沿用上一轮的 22 项配置。扩展候选与它生成相同的 GPU 指令，寄存器用量和启动资源也一致，复测未建立新的性能优势。

## 扩大搜索的范围

- 第一轮评估 137 组。本轮新增 **2,048 组贝叶斯候选**，累计 **2,185 组不同的完整 22 参数配置**。
- 累计 1,804 组通过编译和输出比对，162 组编译失败，219 组输出错误。失败配置均被排除。
- 使用类别高斯过程代理模型、期望改进和 GP-UCB。按异步拷贝、向量化和线程同步的 16 种组合设置探索配额，后半轮增加对低耗时区域的采样。
- 采用异步 CPU 编译队列，最多 24 个编译进程。GPU 输出比对与 CUPTI 计时始终串行。尚未完成的候选仅在选点时使用预测值，预测值没有写入实测记录。
- 22 项均参与组合搜索，具体候选取值完整记录于 metadata.json。18 项布尔参数各有两个选择，另有自动 warp specialization、layout cost model、shared memory merge 和索引位宽的类别选择。baseline 的全部 22 项设为 `None`，由底层 pass 和目标设备采用自身默认值。
- 通过的候选共生成 17 种 CUDA 源码、10 种 GPU 指令段。多组参数配置会生成相同代码。RTX 4090 的架构不启用 Hopper warp specialization 和 WGMMA 路径，此 GEMM 也没有触发全部 reduction 选项。
- 仅搜索这 22 项。GEMM 形状、tile、128 线程、3 级流水线、`PTXAS_VALUES`、`TIR_VALUES` 和原例子保持不变。

## 结果边界

有限搜索不能保证全局最优。这次扩大搜索仍未找到可确认优于上一轮的配置。单次最小值不作为最终性能结论，最终数据采用双方交替复跑 9 次的中位数。

候选输出与原配置对相同的固定随机 FP16 输入逐元素比较。关闭线程同步的候选最多重复比较三次。该筛选不能证明所有输入正确。没有运行项目测试套件或其他算例。

编译并发调整时保留了已完成的记录。第一次停止恰逢 CUPTI 退出，进程崩溃，未完成的观测已丢弃并重新评估。其后在批次之间切换到异步编译队列，GPU 复测使用新进程完成。

## 保存的 22 项配置

最终 `tilelang/cuda/compile_options/kernel.py` 已保留以下值。完整 JSON 同时保存于 `best_config.json` 与 `round2/best_config.json`。

```python
KERNEL_VALUES = {
    'disable_warp_specialized': False,
    'enable_auto_warp_specialization': None,
    'use_async_copy': True,
    'layout_cost_model': None,
    'enable_async_copy': True,
    'disable_wgmma': False,
    'disable_vectorize': False,
    'disable_vectorize_256': False,
    'enable_lower_ldgstg': True,
    'enable_lower_ldgstg_predicated': False,
    'enable_fp32x2_reduction': True,
    'reducer_force_baseline': False,
    'enable_aggressive_shared_memory_merge': False,
    'disable_shared_memory_reuse': False,
    'merge_static_smem': None,
    'storage_rewrite_detect_inplace': False,
    'disable_loop_unswitching': False,
    'loop_unswitching_allow_non_trivial_else': False,
    'config_index_bitwidth': 32,
    'disable_shuffle_elect': False,
    'disable_thread_storage_sync': False,
    'disable_safe_memory_legalize': False,
}
```

## 数据文件

- `result.json` 与 `round2/result.json` 保存最新汇总。
- `all_trials.jsonl` 保存累计 2,185 组记录。
- `trials.jsonl` 保留第一轮 137 组，`round2/trials.jsonl` 保存本轮 2,048 组。
- `round2/final_command.jsonl` 与 `round2/final_*.log` 保存最终 18 次原命令结果。
- `round2/confirm.jsonl` 保存原 baseline、上一轮配置与扩展候选的交替确认。
- `round2/coverage.json` 保存每个参数及 16 个探索分组的实际覆盖数。
- `round2/groups.json` 与 `round2/source_summary.json` 保存 CUDA 源码、GPU 指令与寄存器和启动资源的对应关系。
- `round2/batch_*.json` 保存各批贝叶斯选点及采集方式。
- `round2/scripts/` 保存搜索、确认、原命令复测和汇总脚本。
- `round1_result.json`、`round1_metadata.json` 与 `round1_README.md` 保留第一轮汇总。

所有有效测量使用相同工具链和 GPU。环境继续采用 CUDA 13.0、仓库根目录的 `PYTHONPATH`，以及系统 `libstdc++.so.6` 的 `LD_PRELOAD`。最后 18 次原命令运行均关闭 TileLang 编译缓存。完整环境见 `metadata.json`。
