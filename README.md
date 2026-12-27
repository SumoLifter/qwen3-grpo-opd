<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="从 Qwen3-1.7B-Base 开始的数学与代码后训练 · SFT、GRPO、OPD、OPSD">
</picture>

<p align="center">
  <strong>中文</strong> · <a href="README.en.md">English</a>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">复现指南</a> · <a href="results/opd/experiments.md">OPD 排查</a> · <a href="results/opsd/README.md">OPSD 详情</a> · <a href="controls/opsd/update.py">核心代码</a>
</p>

从纯预训练基座 **Qwen3-1.7B-Base** 从零完成多阶段 SFT、GRPO 与执行反馈自蒸馏（verl + Ray + FSDP + vLLM，统一 3,431 题八项基准）：

- **数学 GRPO**：**1,418 / 1,919**，GSM8K 提至 **82.9%**（超官方 2.8 pp），总分追平官方后训练版（1,420）。
- **代码 GRPO**：**695 / 1,512**，高于官方版（633）**62 题**，HumanEval 由 **47.6% 提至 57.9%**。
- **代码 OPSD**：同源 1.7B 执行反馈自蒸馏，在强 RL 起点上压低截断（**48 → 40**）并净增 **+14 题**（零额外推理开销）。

## 实验结果

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT。数学 GRPO 1,150 → 1,418，代码 GRPO 591 → 695，代码 OPSD 675 → 689">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/grpo-results-mobile.svg">
  <img src="docs/assets/grpo-results.svg" width="100%" alt="八项基准对比：数学 GRPO 1,418（GSM8K 82.9%），代码 GRPO 695（超官方 62 题）">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opsd-results-mobile.svg">
  <img src="docs/assets/opsd-results.svg" width="100%" alt="代码 OPSD：1,512 题总通过数 675 → 689（+14），平均长度 213.1 → 204.0，触顶 48 → 40">
</picture>

[八项完整对照](results/math/benchmark/benchmark_with_upstream.png) · [OPSD 详情](results/opsd/README.md) · [配对统计](results/opsd/benchmark.json)

## 外部 OPD 诊断与关键方法

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opd-diagnosis-zh-mobile.svg">
  <img src="docs/assets/opd-diagnosis-zh.svg" width="100%" alt="14B 外部教师 OPD 诊断与 48 题错误前缀续写：严格通过 129 降至 63、触顶 30 增至 174，EOS 概率由 90.2% 跌至 11.3%；48 题 20% 错答续写给参考解救回 35/48，参考解加报错 33/48，仅报错 11/48。">
</picture>

- **数据清洗与 10.1× 并行沙箱**：正负例校验筛出 **7,753 道**代码题，16 路 Bubblewrap 隔离判题将 256 题回放从 533.1s 压至 **52.7s**。[题库与判题](results/code/cleaning.md) · [4→8 采样对照](results/math/GRPO80_FINAL_REPORT.md)
- **定位 14B 外部 OPD 退化**：外部教师把停止符概率从 90.2% 压低至 **11.3%**，叠按 token 平均导致超长截断错答主导梯度。[完整排查](results/opd/experiments.md) · [单步对照](results/opd/README.md)
- **同源执行反馈自蒸馏（OPSD）**：改用自身 1.7B EMA 教师（过测解为主、报错为辅）并按回答等权平均、过滤截断样本，抑制长度失控并稳定提分。[实现代码](controls/opsd/update.py) · [反馈构造](results/opsd/feedback.svg)

## 本地核验

```bash
cd scripts && python -B check_results.py
```

[复现指南](docs/reproduction.md) · [训练入口](scripts/run_math.py) · [评测脚本](evaluation/evaluate_shared_pool_3gpu.py)
