# Learning from code execution with on-policy self-distillation

[中文](README.md) · **English** · [Project overview](../../README.en.md)

When one of four programs passes, can we transfer that success to a single attempt? We give the teacher a working program and useful execution feedback, then train on the student's own tokens. Evaluation requires one answer from the student.

## Matched evaluation on 1,512 problems

| H20 / BF16 | HumanEval | MBPP-all | LCB stdin subset | Solved | Mean tokens | At limit | Repeated tail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code GRPO step 192 | 92 | 501 | 82 | 675 | 213.12 | 48 | 27 |
| Mixed difficulty, `mixed_1024` | 93 | 503 | 84 | 680 | 206.99 | 42 | 22 |
| **Execution feedback, D16** | **98** | **507** | 84 | **689** | 204.02 | 40 | 26 |
| D16 continuation, 32 additional updates | 95 | 505 | **86** | 686 | **197.07** | **34** | **16** |

D16 gained **31** solves and lost **17** relative to the H20 baseline. Net gains were six on HumanEval, six on MBPP and two on stdin. Re-executing 243 answers across 81 tasks with disagreements or timeouts reproduced all verdicts. The continuation raised the training limit from 1,024 to 2,048 tokens with an unchanged evaluation budget. [Anonymous matched counts](benchmark.json)

Evaluation used one greedy answer at temperature 0, a 2,048-token response budget and a 6,144-token context. The suite combines HumanEval (164), MBPP-all (974) and a fixed LiveCodeBench stdin subset (374, up to 12 tests each). An extracted program must pass all supplied checks. Length limits and tail repetitions can overlap. The **0.93 percentage point** gain describes this training path under one evaluation protocol.

## What the teacher sees

![Three sources for the teacher's 256 reference programs](feedback.svg)

1. **Screen tasks.** The first 16 updates used 32 medium tasks and 32 with zero historical successes in four attempts. The next stage kept tasks with one to three successes in four samples from that checkpoint. We retested the shortest eligible passing solution per task.
2. **Sample and run tests.** Each D update used two stdin and two function tasks, with four fresh answers per task. Empty, truncated or repetitive answers were excluded. D16 covered 64 problems, 256 answers and 42,367 supervised tokens.
3. **Build teacher context.** For 109 passing answers the teacher saw the answer itself. For 83 failed attempts it saw the shortest passing sibling. For 64 it saw the rechecked screening solution. Of the 147 failures, 143 also supplied a useful error. The student only received the problem.

This design draws on [OPSD's privileged context](https://arxiv.org/abs/2601.18734) and [SDPO's environmental feedback](https://arxiv.org/abs/2601.20802). The 1.7B teacher incorporates 1% of the updated student's weights after each step. Inference uses the student alone.

## Alignment and objective

Each model predicts the first answer token from its own last prompt position. Both score the same student answer IDs through natural EOS. We retain the student's top 20 tokens at each position and pool the remaining vocabulary into one bin for each distribution. We compute reverse KL over those 21 bins, average over tokens per answer, then average over eligible answers. We used FP32 master weights, BF16 forward passes, AdamW, a learning rate of 1e-6 and gradient norm clipping at 1.

Full-vocabulary mean reverse and forward KL were 0.2853 and 0.1045. At the first, middle and final positions, top-20 overlap averaged 63.08%. The student's top 20 tokens held 98.76% of the teacher's mass. These diagnostics measure set agreement and probability coverage separately. [Per-step metrics and parameter drift](training.json) · [Update code](../../controls/opsd/update.py)

## How much of a failed attempt can a teacher repair?

For 48 diagnostic tasks from training sources we fixed a fraction of a failed solution and asked the same 1.7B model to complete it greedily. With 20% fixed, the problem alone yielded 14 passes and a passing program plus feedback yielded 33. At 80% the counts were one and four. The probe measures repair under a fixed prefix. D16 trains on all eligible positions. [Four prompt conditions](prefix_probe.json)

## Verify locally

We nominated checkpoints on 200 development tasks, then checked 199 more function tasks. The rule combined solve counts, function retention, length and repetition. D16 scored 287/399 and its parent scored 288/399. Test scores were recorded after selection. The [V100 FP16 run](../code/README.md) is tracked separately.

Run `python -B scripts/check_opsd.py` from the repository root with the Python standard library. The script reads the [selection record](selection.json) and [outcome counts](benchmark.json). Each four-bit pattern corresponds to the baseline, mixed checkpoint, D16 and continuation, in that order. For example, `0011` counts problems solved by the last two models only. With PyTorch installed, run `python -B controls/opsd/test_update.py` to check the portable update on CPU. Full training requires a model, a sampler, problem data and an isolated judge supplied separately.
