<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="Qwen3-1.7B · Math and Code Post-Training · GRPO, OPD, OPSD">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">Guide</a> · <a href="controls/opsd/update.py">Code</a>
</p>

**How can a model learn from math scores and code execution?** We trace Qwen3-1.7B from sampling and grading to parameter updates across group relative policy optimization (GRPO), on-policy distillation (OPD) and on-policy self-distillation (OPSD).

## Results

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Math GRPO 1,404 → 1,418 of 1,919. Code GRPO 591 → 695 and code OPSD 675 → 689 of 1,512.">
</picture>

The figures count solved tasks. Each gain is relative to its own starting checkpoint. We evaluated both GRPO runs on V100 in FP16. Code OPSD branched from GRPO step 192, with both checkpoints evaluated on H20 in BF16.

<details>
<summary><strong>V100 results across eight benchmarks</strong></summary>

| Checkpoint | Math | Code |
| :-- | --: | --: |
| LowMix SFT, start of code GRPO | 1,150 | 591 |
| Expanded GRPO step 80, start of the final math runs | 1,404 | 599 |
| Math GRPO, staged sampling, step 50 | **1,418** | 616 |
| Code GRPO, step 242 | 1,203 | **695** |
| Official Qwen3-1.7B evaluated here | 1,420 | 633 |

The five math sets contain 1,919 tasks and the three code sets contain 1,512. The validation-selected math checkpoint solved 14 more problems than its immediate parent (paired p = 0.295). Code GRPO started separately from LowMix SFT. [Comparison chart](results/math/benchmark/benchmark_with_upstream.png) · [Protocol](results/math/benchmark/protocol.json)

</details>

## Self-distillation from code execution

**If a model writes a working program in one of four attempts, can it learn to get it right on the first try?**

1. **Sample and test.** The student writes four programs per problem. The judge runs the training tests on each one.
2. **Build feedback.** The teacher sees a passing program and any useful error message. When all four fail, we use a solution verified during screening.
3. **Align predictions.** An exponential moving average of the student serves as the teacher. Both models predict the next token along the student’s program. We keep the student’s top 20 tokens and pool the remaining probability into one bin for each model. We update the student using reverse KL over these 21 outcomes.

At evaluation the student sees only the problem and gets one greedy attempt. Across two stages, the solve rate rose **from 44.64% to 45.57%** on 1,512 tasks, a net gain of 12 function problems and two stdin problems.

<details>
<summary><strong>H20 scores and response lengths</strong></summary>

| H20 | HE | MBPP | LCB |
| :-- | --: | --: | --: |
| Start | 92 | 501 | 82 |
| Mix | 93 | 503 | 84 |
| D16 | **98** | **507** | **84** |

HumanEval has 164 tasks and MBPP-all has 974. We use a fixed LiveCodeBench subset of 374 stdin tasks with up to 12 tests per task.

The GRPO step 192 baseline, mixed-difficulty model and D16 solved **675 → 680 → 689** tasks. Their responses averaged 213.12, 206.99 and 204.02 tokens. The number of answers at the 2,048-token limit fell from 48 to 42 to 40. [Matched outcomes](results/opsd/benchmark.json)

</details>

[Training method](results/opsd/README.en.md) · [PyTorch code](controls/opsd/update.py) · [Metrics](results/opsd/training.json) · [Verification](scripts/check_opsd.py)

## Three training findings

### Why did fewer tokens take longer?

We sampled four answers per math problem and added four only when all four passed or all four failed. Over 100 steps, this produced **35.9% fewer tokens** than always sampling eight. The extra generation calls raised the cost from 19.22 to 20.99 GPU-hours on three V100s.

[Five-run comparison](results/math/GRPO80_FINAL_REPORT.md) · [Math analysis](docs/math-investigations.md)

### Did all eight programs really fail?

One task allowed multiple correct outputs. Changing only the checker took the same eight answers from **zero to four passes** on 59 tests. A separate replay of 61,952 training answers showed that grading errors flipped the signs of 19 group-relative advantages.

[Screening 7,753 tasks](results/code/cleaning.md) · [Reward code](controls/code/binary_reward.py) · [Code results](results/code/README.md)

### What happened after the correct answer?

In a math OPD run with a 14B teacher, strict solves fell from 129 to 63 on 300 validation tasks. Reading the last complete answer box in the same responses showed an increase from 131 to 136. In a separate one-step comparison on 192 fixed trajectories, changing the loss from GRPO to OPD produced **34 more tokens** per answer on average.

[Stopping behavior](results/opd/experiments.md) · [Paired update](results/opd/README.md)

## Verify locally

From the repository root, use the Python standard library to verify file hashes, check validation selection and recompute the totals.

```bash
cd scripts
python -B check_results.py
```

[Training](scripts/run_math.py) · [Evaluation](evaluation/evaluate_shared_pool_3gpu.py) · [Checks](scripts/check_results.py) · [Sources](results/provenance.json)
