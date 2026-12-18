# GEMM 的 layout 候选调优记录

2026 年 12 月 18 日，在 GPU 2（RTX 4090，SM 89）上运行仓库的 `examples/gemm/example_gemm.py`。仅以 CUPTI 测得的 kernel runtime 为优化目标。**这次没有测到可归因于手动 layout 的性能提升。** 贝叶斯搜索选中候选 0，默认 cost model 也选择了它。5 种有效组合生成了完全相同的 CUDA 源码和 SASS。

## 独立复测

| 策略 | 组件 0 到 6 实际选择 | 30 组交错复测的 kernel 耗时中位数 |
| --- | --- | ---: |
| 全默认，自动选择 | 0, 0, 0, 0, 0, 0, 0 | 32.884336 µs |
| 贝叶斯搜索选出的手动配置 | 0, 0, 0, 0, 0, 0, 0 | 32.883392 µs |

耗时降低 0.002873%，加速比为 1.000029×，差值约 0.94 ns。按组有放回重采样 20,000 次，耗时降幅的 95% bootstrap 区间为 −0.0404% 至 +0.0428%。降幅按 `100 × (1 − 手动中位数 / 基线中位数)` 计算，加速比为 `基线中位数 / 手动中位数`。

两种顺序各 15 组，顺序随机打乱。自动先测时，自动和手动分别为 32.8763 和 32.8933 µs。手动先测时，自动和手动分别为 32.8925 和 32.8730 µs。先后顺序改变后，差值方向也改变了。比较采用全部 30 组独立复测数据，未混入搜索阶段的计时。

## 配置与候选

原例保持 M = N = K = 1024，分块 128 × 128 × 32，128 线程，3 级流水线，FP16 输入和输出，FP32 累加。未改变 GEMM 参数。两组都把 PTXAS、TIR、kernel 和 schedule 的集中覆盖值设为 `None`，交给编译器和工具链使用原生默认值。自动模式的导出清单中 `pass_configs` 为空，默认 cost model 是 `register-count`。

```python
# 对应 tilelang/cuda/compile_options/layout.py 的 LAYOUT_VALUES
baseline = dict(selection="auto", default_candidate=0, choices={}, dump_dir=None)
best_manual = dict(selection="manual", default_candidate=0, choices={0: 0}, dump_dir=None)
```

组件 1 到 6 都只有候选 0，因此设 `default_candidate=0`，只调整 `choices[0]` 即可覆盖所有有效组合。其他默认编号必须再逐一覆盖这些组件，得到的选择仍在这 5 种组合内。`dump_dir` 只控制诊断导出，正式计时关闭导出。每种策略都检查了导出时和关闭导出后生成的 CUDA 和 SASS 哈希是否一致。

| 组件 0 的候选 | 推断起点 | 试验轮数 | 搜索时各轮中位数的中位数（µs） |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 6 | 32.8010 |
| 1 | 7 | 6 | 32.8041 |
| 2 | 8 | 6 | 32.8044 |
| 3 | 9 | 6 | 32.8094 |
| 4 | 10 | 6 | 32.8098 |

[推断流程](../../src/transform/layout_inference/layout_inference.cc#L609)先处理严格约束和公共约束，再在自由推断阶段尝试不同起点。本例中，[MMA 的布局推断](../../tilelang/cuda/op/gemm/gemm_mma.py#L42)为两个共享内存输入确定 swizzle，并确定输出 fragment 的映射。不同起点最终得到同一组 buffer 和循环布局。清单中的 5 个编号对应 5 次推断尝试，去重后只有 1 种布局。

## 搜索和验证方法

- 使用无序类别高斯过程，建模对数耗时。每轮取 3 次 `profiler.do_bench(backend="cupti", input_tensors=inputs)` 的中位数，同进程使用同一对输入。每次 profiler 测量依照原例进行预热和重复发射，排除缓存清理时间。编译、候选导出、输入准备和数值校验均不计入目标。
- 先对 5 个候选各测 1 轮，再进行 25 轮贝叶斯优化。以 7 次自动基线的中位数取对数作为先验中心。相同类别的核值为 0.10²，不同类别为 0，观测噪声标准差设为 0.025。每次选后验均值减 2 倍后验标准差最小者，最终按对数耗时的后验均值选出候选。ID 的数值距离不参与建模。
- 使用固定随机种子 20261218。自动结果与禁用 TF32 的 FP32 矩阵乘、再转 FP16 的参考输出核对，容差为 `atol=0.03125, rtol=0.001`。5 个手动候选在这组输入上均与自动输出逐元素完全一致。
- 从实际 NVCC 编译产物调用 `cuobjdump --dump-sass` 比较机器指令。整个 cubin 会包含临时目录和内部符号名，因此比较的是反汇编及其中的指令编码。自动及所有手动候选的 CUDA 和 SASS 各只有一个 SHA-256 值。原始测量文件以毫秒为单位。

## 独立进程运行原始示例

首次全默认运行记录在 [baseline_command.txt](baseline_command.txt)，得到 35.0850 µs。搜索后首次手动运行 [manual_command.txt](manual_command.txt) 得到 32.8054 µs，紧接着的 [自动重跑](baseline_replay.txt) 为 35.1625 µs。单次运行受测量波动影响，以下另取 6 组独立进程复测，每组运行两次原始示例，交替先后顺序。

| 组号 | 先测策略 | 自动（µs） | 手动（µs） |
| ---: | --- | ---: | ---: |
| 0 | 自动 | 35.2212 | 35.1505 |
| 1 | 手动 | 35.2605 | 32.7869 |
| 2 | 自动 | 35.2331 | 32.7463 |
| 3 | 手动 | 32.7732 | 32.7743 |
| 4 | 自动 | 33.4800 | 35.1533 |
| 5 | 手动 | 35.2626 | 34.6079 |
| **中位数** | | **35.2272** | **33.6974** |

这 6 组独立进程的中位数显示耗时降低 4.34%。枚举 6⁶ 个配对 bootstrap 样本，降幅的 95% 区间为 −4.18% 至 +7.02%。两个模式各自都出现过约 32.8 µs 和 35.2 µs 的读数。独立进程重新初始化 CUDA 并生成随机输入，测量波动较大。结合相同的机器指令，以及同一进程、同一输入下 30 组交错复测的结果，无法将 4.34% 的差值归因于 layout。

## 复现与记录

从仓库根目录运行以下命令。复现需要本次 layout 推断实现和配套的本地构建库。请选用空闲的 GPU，下列 UUID 为本次使用的设备。每次搜索使用新的结果目录，避免与已有数据混合。

```bash
export CUDA_VISIBLE_DEVICES=GPU-2338238f-6cd9-74a9-74ed-002b7ad55a58
B=benchmark/gemm_layout_20261218
bash "$B/run.sh" example
bash "$B/run.sh" example "$B/results/best_config.json"
R="$B/rerun_$(date +%Y%m%d_%H%M%S)"
bash "$B/run.sh" search "$R"
python "$B/replay.py" "$R"
```

[run.sh](run.sh) 在临时 Python 包副本中清除上次调优的覆盖值。实验开始时，工作区缺少后端仍需导入的 `ptxas.py`，脚本在副本中从 Git 提交 `45c74fbc` 读取该文件，再禁用其预设参数。脚本使用本地构建的 `build/lib/libtilelang.so`，关闭 TileLang 缓存。示例模式执行 `python examples/gemm/example_gemm.py`。实验结束后，临时副本自动删除，工作区的编译器配置和示例保持原状。

| 文件 | 内容 |
| --- | --- |
| [result.json](results/result.json) · [confirmation.jsonl](results/confirmation.jsonl) | 主结果、置信区间和 30 组配对复测的顺序与耗时 |
| [baseline_config.json](results/baseline_config.json) · [best_config.json](results/best_config.json) | 两种 `LAYOUT_VALUES` 策略 |
| [candidates.json](results/candidates.json) · [layouts.json](results/layouts.json) | 自动模式的候选清单摘要和组件 0 的去重布局 |
| [builds.json](results/builds.json) · [metadata.json](results/metadata.json) | 实际选中的编号、代码哈希、校验结果、硬件环境与各组默认参数 |
| [search.py](search.py) · [search.json](results/search.json) · [trials.jsonl](results/trials.jsonl) | 搜索实现、后验估计、每轮采集函数值与 90 次 CUPTI 测量 |
| [replay.py](replay.py) · [commands.jsonl](results/commands.jsonl) · [command_result.json](results/command_result.json) | 独立进程复测脚本、原始输出与统计 |

候选编号依赖函数、编译器版本和目标设备。本次结论仅适用于这组固定参数与构建。
