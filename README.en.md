# Qwen3-1.7B for math and code · GRPO and on-policy self-distillation

[中文](README.md) · **English**

We study how math grades and code execution results can guide Qwen3-1.7B during training. The project covers adaptive sampling for GRPO, on-policy distillation (OPD) and execution-guided on-policy self-distillation (OPSD). Each experiment connects sampled answers, training signals, validation and matched evaluation.

## Code self-distillation · H20 / BF16

**The student solved 14 more of the same 1,512 problems in one greedy attempt per task, improving from 44.64% to 45.57%.** Only the teacher receives passing programs and execution feedback during training. At inference the student sees the problem alone.

| Checkpoint | HumanEval / 164 | MBPP / 974 | LCB stdin subset / 374 | Solved / 1,512 | Hit token limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code GRPO step 192, reevaluated on H20 | 92 | 501 | 82 | 675 | 48 |
| Mixed-difficulty self-distillation | 93 | 503 | 84 | 680 | 42 |
| Execution-guided self-distillation D16 | **98** | **507** | **84** | **689** | **40** |

At the D16 stage the current student samples four solutions per problem. We run the tests and give an exponential moving average of the student a passing solution and any useful error message. If all four attempts fail, a rechecked program from screening provides the reference. Both models score the same student tokens, so we can align their predictions position by position.

[Method and matched results](results/opsd/README.en.md) · [PyTorch implementation](controls/opsd/update.py) · [Offline verification](scripts/check_opsd.py)

## Math and code GRPO · V100 / FP16

The original eight-benchmark comparison uses a separate evaluation environment. The H20 gain above is measured against the H20 rerun of step 192. Step 242 below is a separate validation-selected GRPO checkpoint.

| Checkpoint | Math, 5 sets / 1,919 | Code, 3 sets / 1,512 |
| --- | ---: | ---: |
| LowMix SFT, start of the training lineage | 1,150 | 591 |
| Expanded GRPO step 80, parent of the final math runs | 1,404 | 599 |
| Math GRPO, staged sampling, validation-selected step 50 | **1,418** | 616 |
| Code GRPO step 242, trained separately from LowMix | 1,203 | **695** |
| Official post-trained Qwen3-1.7B, evaluated here | 1,420 | 633 |

[Eight-benchmark comparison chart](results/math/benchmark/benchmark_with_upstream.png)

## Sampling, grading and distillation diagnostics

**Math · Fewer tokens took more GPU time.** Five runs shared the same starting weights and 3,036 candidate problems. We tried drawing four answers first, adding four only when the initial answers were all right or all wrong. Across 100 updates this generated **35.9% fewer tokens** than always drawing eight. Extra generation calls raised the cost from **19.22 to 20.99 GPU-hours** on three V100s. The validation-selected checkpoint solved 14 more math problems than its immediate parent; the paired difference was inconclusive (p = 0.295). [Training analysis](docs/math-investigations.md) · [Five-run comparison](results/math/GRPO80_FINAL_REPORT.md)

**Code · A grader can turn valid programs into negative training signals.** We separated standard-input, function and assertion tasks, tested reference solutions and negative controls, and admitted 7,753 problems. On one construction task with multiple valid outputs, changing only the checker took the same eight answers from **zero to four passes** on 59 legal tests. In a separate replay of 61,952 actual training answers, at least ten false negatives changed the signs of **19 group-relative advantages**. [Data and reward audit](results/code/cleaning.md) · [Code results](results/code/README.md)

**Distillation · The student sometimes kept writing after finding the answer.** By step 550 of a 14B-teacher run, strict validation solves fell from **129 to 63/300**. Accepting the last complete answer box even when text followed it gave **131→136** on the same outputs. We aligned prompts and problem order, downweighted truncated answers and lowered sampling temperature. Finally, we held 192 answers fixed and changed only the loss for one update. OPD produced answers **34 tokens longer** on average than GRPO; the accuracy difference remained uncertain. [OPD attempts and outcomes](results/opd/experiments.md)

Run `python -B scripts/check_results.py` to verify file hashes and rebuild both sets of totals. Checkpoints were selected on validation data. The code total includes our fixed standard-input subset of LiveCodeBench. [Evaluation protocol](results/math/benchmark/protocol.json) · [Reproduction notes](docs/reproduction.md) · [Source records](results/provenance.json)
