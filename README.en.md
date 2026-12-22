<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="Math and code post-training from Qwen3-1.7B-Base · SFT, GRPO, OPD, OPSD">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">Guide</a> · <a href="controls/opsd/update.py">Code</a>
</p>

Post-trained from scratch starting from the pretrained **Qwen3-1.7B-Base** checkpoint across a unified 3,431-task eight-benchmark suite:

- **Math GRPO** reaches **1,418 / 1,919** (GSM8K **82.9%**), virtually matching the official post-trained Qwen3-1.7B (1,420);
- **Code GRPO** reaches **695 / 1,512**, **62 tasks ahead** of the official post-trained model (633);
- **Code OPSD** adds another **+14 solved tasks** on top of a strong RL checkpoint with shorter outputs, using only execution-guided self-distillation with no larger teacher model.

## Results

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT. Math GRPO 1,150 → 1,418 / 1,919 (+268), Code GRPO 591 → 695 / 1,512 (+104), Code OPSD 675 → 689 / 1,512 (+14).">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/grpo-results-mobile.svg">
  <img src="docs/assets/grpo-results.svg" width="100%" alt="Eight-benchmark comparison: Math GRPO 1,150 → 1,418 (+268, GSM8K 82.9%, Official 1,420), Code GRPO 591 → 695 (+104, MBPP 52.3%, HumanEval 57.9%, LCB 24.3%, Official 633).">
</picture>

[Full eight-benchmark chart](results/math/benchmark/benchmark_with_upstream.png) · [Protocol](results/math/benchmark/protocol.json)

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opsd-results-mobile.svg">
  <img src="docs/assets/opsd-results.svg" width="100%" alt="Code OPSD across 1,512 tasks: total solved 675 → 680 → 689 (+14), HumanEval 92 → 98 (+6), MBPP 501 → 507 (+6), LCB subset 82 → 84 (+2), mean length 213.1 → 204.0 tokens, capped 48 → 40.">
</picture>

[OPSD details](results/opsd/README.en.md) · [Matched outcomes](results/opsd/benchmark.json)

## Key Methods

- **Adaptive GRPO Sampling (4→8).** Instead of sampling a fixed 8 rollouts per problem, we sample 4 first and generate 4 more only when all 4 pass or all 4 fail. Across five matched runs, this cuts generated tokens by **35.9%** for the same number of mixed-reward groups while achieving the highest math score (1,418 vs. 1,394 for fixed-8). [Report](results/math/GRPO80_FINAL_REPORT.md) · [Training curves](results/math/training_dynamics.png)
- **Execution-Guided Self-Distillation (OPSD).** Without a larger teacher model, an exponential moving average (EMA) copy of the 1.7B student acts as teacher—seeing passing programs and error feedback during training—distilling pass@4 capability into single-shot greedy generation with zero deployment overhead. [PyTorch code](controls/opsd/update.py) · [Feedback selection](results/opsd/feedback.svg)
- **Positive/Negative Screening & 10.1× Parallel Sandbox Grading.** Using reference solutions and constant/empty negative controls, we curated **7,753 verifiable coding problems**; 16-worker isolated parallel grading reduced a 256-program replay from **533.1 s to 52.7 s** for high-throughput online code RL. [Data & grading](results/code/cleaning.md) · [Grading code](controls/code/score_rollouts.py)

## Verify Locally

```bash
cd scripts
python -B check_results.py
```

[Guide](docs/reproduction.md) · [OPD comparison](results/opd/README.md) · [Training](scripts/run_math.py) · [Evaluation](evaluation/evaluate_shared_pool_3gpu.py)
