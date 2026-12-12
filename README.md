<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="从 Qwen3-1.7B-Base 开始的数学与代码后训练 · SFT、GRPO、OPD、OPSD">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">复现指南</a> · <a href="controls/opsd/update.py">核心代码</a>
</p>

我们从 **Qwen3-1.7B-Base** 出发。此时模型只经过预训练，尚未做过指令微调或强化学习。

经过两阶段监督微调（SFT），我们从同一份 LowMix 权重分别训练数学和代码模型。两者都采用组内相对策略优化（GRPO）。数学分支还探索了在线策略蒸馏（OPD），代码分支则用执行反馈做在线自蒸馏（OPSD）。

## 实验结果

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT。数学 GRPO 1,404 → 1,418 / 1,919，代码 GRPO 591 → 695 / 1,512，代码 OPSD 675 → 689 / 1,512">
</picture>

图中数字为答对的题数，增量以各项标注的检查点为参照。两组 GRPO 在 V100 上用 FP16 评测。代码 OPSD 从 GRPO 第 192 步继续，起点和终点均在 H20 上用 BF16 评测。

<details>
<summary><strong>查看 V100 八项评测与各训练起点</strong></summary>

| 检查点 | 数学五项 | 代码三项 |
| :-- | --: | --: |
| LowMix SFT 第 10 步，代码 GRPO 起点 | 1,150 | 591 |
| 扩展 GRPO 第 80 步，末轮数学起点 | 1,404 | 599 |
| 数学 GRPO，先答四次再按需补到八次，第 50 步 | **1,418** | 616 |
| 代码 GRPO 第 242 步 | 1,203 | **695** |
| 官方后训练版 Qwen3-1.7B，仅作对照 | 1,420 | 633 |

第一阶段用 5,339 条数学和代码示范做监督微调，按验证集选出第 650 步。第二阶段用 651 条教师示范继续微调，选出 LowMix 第 10 步作为两条路线的共同起点。

数学五项合计 1,919 题，代码三项合计 1,512 题。按验证集选出的数学模型比末轮起点多答对 14 题，配对检验 p = 0.295。[八项对照图](results/math/benchmark/benchmark_with_upstream.png) · [评测协议](results/math/benchmark/protocol.json)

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

## 核心技术与实验验证

### 数学 GRPO · 按需采样

我们让模型每题先答四次，只在全对或全错时追加四次。与每题固定作答八次相比，这种策略在 100 步训练中同样提供了 2,400 个既有正确回答又有错误回答的题组，**生成的 token 数减少了 35.9%**。

[五组实验对照](results/math/GRPO80_FINAL_REPORT.md) · [训练曲线](results/math/training_dynamics.png) · [数学 OPD 单步对照](results/opd/README.md)

### 代码 GRPO · 并行判题与奖励校验

我们按标准输入、函数调用和断言三种方式组织测试，用参考解和负例筛出 **7,753 道训练题**。对同一批 256 份程序做判题回放，16 路并行将耗时从 **533.1 秒缩短到 52.7 秒**，每份程序的得分和奖励写入位置都与串行结果一致。

[题库筛选](results/code/cleaning.md) · [判题实现](controls/code/score_rollouts.py) · [计时记录](results/code/cleaning/grading_time.json)

### 代码 OPSD · 用接写实验验证教师反馈

我们选取 48 道题，保留原程序前 20% 的代码，让同一个 1.7B 模型接着写。只提供题面时，接写结果有 14 道通过测试。再提供参考解和报错信息，通过数提高到 **33 道**。自蒸馏时，只有教师能看到这些额外信息，部署时只需加载学生模型。

[四种提示的接写结果](results/opsd/prefix_probe.json) · [教师如何选择参考解](results/opsd/feedback.svg) · [蒸馏实现](controls/opsd/update.py)

## 本地核验

在仓库根目录运行下列命令，即可用 Python 标准库校验文件哈希、检查验证集选出的模型并重算成绩。

```bash
cd scripts
python -B check_results.py
```

[训练入口](scripts/run_math.py) · [评测脚本](evaluation/evaluate_shared_pool_3gpu.py) · [校验脚本](scripts/check_results.py) · [文件来源](results/provenance.json)
