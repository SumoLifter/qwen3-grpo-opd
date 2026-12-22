<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="从 Qwen3-1.7B-Base 开始的数学与代码后训练 · SFT、GRPO、OPD、OPSD">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">复现指南</a> · <a href="controls/opsd/update.py">核心代码</a>
</p>

从纯预训练基座 **Qwen3-1.7B-Base** 从零后训练，在统一 3,431 题八项基准上：

- **数学 GRPO** 达到 **1,418 / 1,919**（GSM8K **82.9%**），基本追平官方后训练版 Qwen3-1.7B（1,420）；
- **代码 GRPO** 达到 **695 / 1,512**，高于官方版（633）**62 题**；
- **代码 OPSD** 无须更大教师模型，仅用执行反馈在线自蒸馏即可在强 RL 起点上再净增 **14 题**，且输出更短。

## 实验结果

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT。数学 GRPO 1,150 → 1,418 / 1,919（+268），代码 GRPO 591 → 695 / 1,512（+104），代码 OPSD 675 → 689 / 1,512（+14）">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/grpo-results-mobile.svg">
  <img src="docs/assets/grpo-results.svg" width="100%" alt="八项基准对比表：数学 GRPO 1,150 → 1,418（+268，GSM8K 82.9%，官方 1,420），代码 GRPO 591 → 695（+104，MBPP 52.3%，HumanEval 57.9%，LCB 24.3%，官方 633）">
</picture>

[八项完整对照](results/math/benchmark/benchmark_with_upstream.png) · [评测协议](results/math/benchmark/protocol.json)

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opsd-results-mobile.svg">
  <img src="docs/assets/opsd-results.svg" width="100%" alt="代码执行反馈自蒸馏（OPSD）：1,512 题总通过数 675 → 680 → 689（+14），HumanEval 92 → 98（+6），MBPP 501 → 507（+6），LCB 子集 82 → 84（+2），平均长度 213.1 → 204.0，触顶 48 → 40">
</picture>

[OPSD 详情](results/opsd/README.md) · [配对统计](results/opsd/benchmark.json)

## 关键方法

- **按需补采 GRPO（4→8）**　区别于常规每题固定采 8 次，先采 4 次、仅在全对或全错时追加 4 次。凑齐同等有效题组**少生成 35.9% token**，同时取得五组对照中最高的数学成绩（1,418 vs. 固定八答 1,394）。[实验报告](results/math/GRPO80_FINAL_REPORT.md) · [训练曲线](results/math/training_dynamics.png)
- **执行反馈在线自蒸馏（OPSD）**　不依赖更大的教师模型，用学生自身的 1.7B EMA 副本作为教师——训练时仅教师可见过测代码与报错信息，把“多次里写对一次”转化为“一次写对”，推理零额外开销。[实现代码](controls/opsd/update.py) · [反馈构造](results/opsd/feedback.svg)
- **正负例清洗与 10.1× 并行沙箱判题**　用参考解和常量/空实现负例筛出 **7,753 道高质量代码训练题**，配合 16 路隔离并行判题将回放耗时从 **533.1 秒压至 52.7 秒**，支撑高吞吐代码 RL。[题库与判题](results/code/cleaning.md) · [判题实现](controls/code/score_rollouts.py)

## 本地核验

```bash
cd scripts
python -B check_results.py
```

[复现指南](docs/reproduction.md) · [OPD 对照](results/opd/README.md) · [训练入口](scripts/run_math.py) · [评测脚本](evaluation/evaluate_shared_pool_3gpu.py)
