<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="Qwen3-1.7B · Math and Code Post-Training · GRPO, OPD, OPSD">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">复现指南</a> · <a href="controls/opsd/update.py">核心代码</a>
</p>

**怎样把数学题的判分和程序的执行结果变成训练信号？** 我们用 Qwen3-1.7B 研究组内相对策略优化（GRPO）、在线策略蒸馏（OPD）和在线自蒸馏（OPSD），记录从采样、判分到参数更新的全过程。

## 实验结果

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="数学 GRPO 1,404 → 1,418 / 1,919，代码 GRPO 591 → 695 / 1,512，代码 OPSD 675 → 689 / 1,512">
</picture>

图中数字是答对的题数，增量均相对各自的训练起点。两组 GRPO 在 V100 上用 FP16 评测。代码 OPSD 从 GRPO 第 192 步继续，起点和终点均在 H20 上用 BF16 评测。

<details>
<summary><strong>查看 V100 八项评测与各训练起点</strong></summary>

| 检查点 | 数学五项 | 代码三项 |
| :-- | --: | --: |
| LowMix SFT，代码 GRPO 起点 | 1,150 | 591 |
| 扩展 GRPO 第 80 步，末轮数学起点 | 1,404 | 599 |
| 数学 GRPO，先答四次再按需补到八次，第 50 步 | **1,418** | 616 |
| 代码 GRPO 第 242 步 | 1,203 | **695** |
| 官方 Qwen3-1.7B，按本项目协议实测 | 1,420 | 633 |

数学五项合计 1,919 题，代码三项合计 1,512 题。按验证集选出的数学模型比末轮起点多答对 14 题，配对检验 p = 0.295。代码 GRPO 从 LowMix SFT 独立训练。[八项对照图](results/math/benchmark/benchmark_with_upstream.png) · [评测协议](results/math/benchmark/protocol.json)

</details>

## 用代码执行反馈做自蒸馏

**同一道题，模型写四次能对一次，怎样让它第一次就写对？**

1. **采样与判分**　学生每题独立生成四份程序，判题器逐一运行训练用例。
2. **构造反馈**　教师能看到通过测试的程序和可用的报错信息。若四份都没通过，就用预筛时验证过的解法。
3. **对齐预测**　教师是学生权重的指数滑动平均副本。两者沿学生写出的代码预测下一个 token，保留学生概率最高的 20 项，将其余概率合并为一项，用这 21 项的反向 KL 更新学生。

评测时学生只看题面，每题贪心作答一次。经过两阶段自蒸馏，1,512 道代码题的通过率从 **44.64% 提至 45.57%**，函数题多过 12 道，标准输入题多过 2 道。

<details>
<summary><strong>查看 H20 分项成绩与输出长度</strong></summary>

| H20 | HE | MBPP | LCB |
| :-- | --: | --: | --: |
| 起点 | 92 | 501 | 82 |
| 混合组 | 93 | 503 | 84 |
| D16 | **98** | **507** | **84** |

HumanEval 共 164 题，MBPP 全集 974 题。LiveCodeBench 取固定的 374 道标准输入题，每题最多 12 个测试。

从 GRPO 第 192 步到混合难度组，再到 D16，通过数依次为 **675 → 680 → 689**。平均输出长度为 213.12、206.99、204.02 个 token，达到 2,048 token 上限的回答分别有 48、42、40 份。[配对统计](results/opsd/benchmark.json)

</details>

[训练流程](results/opsd/README.md) · [PyTorch 实现](controls/opsd/update.py) · [分布指标](results/opsd/training.json) · [逐题核验](scripts/check_opsd.py)

## 训练中发现的三个问题

### 生成得少，为什么训练更慢？

数学 GRPO 每题先答四次，全对或全错时才补到八次。与固定八答相比，100 步少生成了 **35.9% 的 token**。追加采样增加了调用次数，三张 V100 的总消耗从 19.22 增至 20.99 卡时。

[五组采样对照](results/math/GRPO80_FINAL_REPORT.md) · [数学训练复盘](docs/math-investigations.md)

### 八份程序都没通过，问题出在哪里？

一道允许多种正确输出的构造题，保留相同的八份程序和 59 个用例，只改判题逻辑，通过数就从 **0 变成 4**。重放 61,952 份训练回答后，发现误判改变了 19 份回答的组内优势符号。

[7,753 道训练题的筛选](results/code/cleaning.md) · [奖励实现](controls/code/binary_reward.py) · [代码评测](results/code/README.md)

### 算对了，为什么还在写？

用 14B 教师做数学 OPD 时，300 道验证题按严格格式判分，正确数从 129 降至 63。读取相同输出里最后一个完整答案框，正确数却从 131 增至 136。另用同一批 192 份回答只换损失、各更新一步，OPD 比 GRPO 平均多生成 **34 个 token**。

[终止行为分析](results/opd/experiments.md) · [单步损失对照](results/opd/README.md)

## 本地核验

在仓库根目录运行下列命令，即可用 Python 标准库校验文件哈希、检查验证集选出的模型并重算成绩。

```bash
cd scripts
python -B check_results.py
```

[训练入口](scripts/run_math.py) · [评测脚本](evaluation/evaluate_shared_pool_3gpu.py) · [校验脚本](scripts/check_results.py) · [文件来源](results/provenance.json)
