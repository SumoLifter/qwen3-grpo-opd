<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="Math and code post-training from Qwen3-1.7B-Base · SFT, GRPO, OPD, OPSD">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">Guide</a> · <a href="controls/opsd/update.py">Code</a>
</p>

We started from **Qwen3-1.7B-Base**, the pretrained checkpoint before any instruction tuning or reinforcement learning.

Two stages of supervised fine-tuning (SFT) gave us a shared LowMix checkpoint. We then trained separate math and code models with group relative policy optimization (GRPO). We also explored on-policy distillation (OPD) for math and on-policy self-distillation (OPSD) with execution feedback for code.

## Results

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT. Math GRPO 1,404 → 1,418 of 1,919. Code GRPO 591 → 695 and code OPSD 675 → 689 of 1,512.">
</picture>

Scores count solved tasks. Each gain is relative to the indicated checkpoint. We evaluated both GRPO runs on V100 in FP16. Code OPSD branched from GRPO step 192, with both checkpoints evaluated on H20 in BF16.

<details>
<summary><strong>V100 results across eight benchmarks</strong></summary>

| Checkpoint | Math | Code |
| :-- | --: | --: |
| LowMix SFT step 10, start of code GRPO | 1,150 | 591 |
| Expanded GRPO step 80, start of the final math runs | 1,404 | 599 |
| Math GRPO, staged sampling, step 50 | **1,418** | 616 |
| Code GRPO, step 242 | 1,203 | **695** |
| Official post-trained Qwen3-1.7B, reference only | 1,420 | 633 |

We used 5,339 math and code examples for the first SFT stage and selected step 650 on validation data. We then fine-tuned on a set of 651 teacher demonstrations and selected LowMix step 10 as the starting point for both branches.

The five math sets contain 1,919 tasks and the three code sets contain 1,512. The validation-selected math checkpoint solved 14 more problems than its immediate parent (paired p = 0.295). [Comparison chart](results/math/benchmark/benchmark_with_upstream.png) · [Protocol](results/math/benchmark/protocol.json)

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

## Methods and experiments

### Math GRPO · Adaptive sampling

We sample four answers per problem. If the group contains both correct and incorrect answers, GRPO can already compare them. We sample four more only when all four pass or all four fail. Over 100 updates, both adaptive and fixed eight-answer sampling supplied 2,400 groups with mixed rewards. Adaptive sampling generated **35.9% fewer tokens**.

[Five-run comparison](results/math/GRPO80_FINAL_REPORT.md) · [Training curves](results/math/training_dynamics.png) · [One-step math OPD study](results/opd/README.md)

### Code GRPO · Parallel grading and reward checks

Using reference solutions and negative controls, we selected **7,753 training problems** across stdin, function calls and assertions. In a replay of the same 256 programs, 16 parallel workers cut grading time **from 533.1 to 52.7 seconds**. Every score and reward position matched the serial run.

[Data selection](results/code/cleaning.md) · [Grading code](controls/code/score_rollouts.py) · [Timing data](results/code/cleaning/grading_time.json)

### Code OPSD · Testing teacher feedback

On 48 diagnostic tasks, we kept the first 20% of each program and asked the same 1.7B model to complete it. With only the problem statement as context, the model solved 14 tasks. With a passing program and error feedback, it solved **33**. During self-distillation, only the teacher sees this extra context. Deployment requires just the student.

[Four prompt conditions](results/opsd/prefix_probe.json) · [How the teacher selects a reference](results/opsd/feedback.svg) · [Distillation code](controls/opsd/update.py)

## Verify locally

From the repository root, use the Python standard library to verify file hashes, check validation selection and recompute the totals.

```bash
cd scripts
python -B check_results.py
```

[Training](scripts/run_math.py) · [Evaluation](evaluation/evaluate_shared_pool_3gpu.py) · [Checks](scripts/check_results.py) · [Sources](results/provenance.json)
