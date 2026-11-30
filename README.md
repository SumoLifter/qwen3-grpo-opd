# Qwen3-1.7B 数学与代码后训练

**中文** · [English](README.en.md)

我们用 Qwen3-1.7B 做数学 GRPO，并用代码 GRPO 和在线策略蒸馏（OPD）作对照。我的主要工作是把每道题的采样、判分和实际参数更新串起来：当分数变化时，可以回到同一批回答，检查是什么造成了变化。

*English summary.* We traced individual answers through sampling, grading and training. Three experiments exposed the trade-offs between generating fewer answers, trusting code tests and imitating a stronger teacher. [Full English overview](README.en.md)

| 哪个模型 | 数学五项 / 1,919 | 代码三项 / 1,512 |
| --- | ---: | ---: |
| LowMix SFT，整条主线起点 | 1,150 | 591 |
| 扩展 GRPO 第 80 步，最后一轮的直接起点 | 1,404 | 599 |
| 数学 GRPO 四补八，第 50 步由验证集选出 | **1,418** | 616 |
| 代码 GRPO 第 242 步，从 LowMix 独立训练 | 1,203 | **695** |
| 官方后训练 Qwen3-1.7B，同协议实测 | 1,420 | 633 |

[各检查点的八榜对照图](results/math/benchmark/benchmark_with_upstream.png)

## 三个实验发现

**数学：少生成，为什么反而更慢？** 五组实验共用一个起点和 3,036 道候选题。我们让每题先答四次，只有四答全对或全错时才补到八次。与固定八答相比，100 步少生成 **35.9%** 的 token，但多轮调用让三张 V100 的总卡时从 **19.22 增到 20.99**。四补八的验证选点比直接起点多答对 14 道数学题，逐题配对差异未达显著（p = 0.295）。[训练复盘](docs/math-investigations.md) · [五组结果与耗时](results/math/GRPO80_FINAL_REPORT.md)

**代码：八条全错，有时错在判题器。** 我们按标准输入输出、函数和断言三种接口清洗代码题，用参考解和负例检查测试，最终准入 7,753 题。一道允许多个正确输出的构造题，在同样的 59 个合法用例上，只换成按题意判分，八条回答从 **0 条通过变为 4 条**。另行重放 61,952 条真实训练回答，确认至少 10 条被错判为零，导致 3 个题组中 **19 条回答的组内优势改变符号**。[清洗与训练问题](results/code/cleaning.md) · [代码评测](results/code/README.md)

**蒸馏：学生算出了答案，为什么还是丢分？** 在一轮 14B 教师蒸馏中，学生到第 550 步的严格正确数从 **129 降到 63/300**。对同一批输出读取最后一个完整答案框，结果却是 **131→136**，说明许多答案写对后仍继续生成。我们试过对齐提示和题序、降低触顶回答权重、降低采样温度，最后在相同的 192 条回答上只换训练损失：单步 OPD 比 GRPO 平均多写 **34 个 token**，正确率差异仍不确定。[OPD 尝试与结论](results/opd/experiments.md)

在仓库根目录运行 `python -B scripts/check_results.py` 可校验文件并重算成绩。八项测试仅用于最终评测，表中选择的检查点均依据验证集。代码三项包含内部 LCB-stdin 子集。[评测协议](results/math/benchmark/protocol.json) · [复现说明](docs/reproduction.md) · [来源记录](results/provenance.json)
