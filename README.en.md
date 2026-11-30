# Post-training Qwen3-1.7B for math and code

[中文](README.md) · **English**

We trained Qwen3-1.7B with math GRPO and studied code GRPO and on-policy distillation (OPD) as separate comparisons. My main contribution was tracing each sampled answer through grading and optimization. That let us inspect the same answers when a benchmark score or training signal changed.

| Checkpoint | Math, 5 sets / 1,919 | Code, 3 sets / 1,512 |
| --- | ---: | ---: |
| LowMix SFT, start of the training lineage | 1,150 | 591 |
| Expanded GRPO step 80, parent of the final math runs | 1,404 | 599 |
| Math GRPO, staged sampling, validation-selected step 50 | **1,418** | 616 |
| Code GRPO step 242, trained separately from LowMix | 1,203 | **695** |
| Official post-trained Qwen3-1.7B, evaluated here | 1,420 | 633 |

[Eight-benchmark comparison chart](results/math/benchmark/benchmark_with_upstream.png)

## Three findings

**Math · Fewer tokens took more GPU time.** Five runs shared the same starting weights and 3,036 candidate problems. We tried drawing four answers first, adding four only when the initial answers were all right or all wrong. Across 100 updates this generated **35.9% fewer tokens** than always drawing eight. Extra generation calls raised the cost from **19.22 to 20.99 GPU-hours** on three V100s. The validation-selected checkpoint solved 14 more math problems than its immediate parent; the paired difference was inconclusive (p = 0.295). [Training analysis](docs/math-investigations.md) · [Five-run comparison](results/math/GRPO80_FINAL_REPORT.md)

**Code · A grader can turn valid programs into negative training signals.** We separated standard-input, function and assertion tasks, tested reference solutions and negative controls, and admitted 7,753 problems. On one construction task with multiple valid outputs, changing only the checker took the same eight answers from **zero to four passes** on 59 legal tests. In a separate replay of 61,952 actual training answers, at least ten false negatives changed the signs of **19 group-relative advantages**. [Data and reward audit](results/code/cleaning.md) · [Code results](results/code/README.md)

**Distillation · The student sometimes kept writing after finding the answer.** By step 550 of a 14B-teacher run, strict validation solves fell from **129 to 63/300**. Accepting the last complete answer box even when text followed it gave **131→136** on the same outputs. We aligned prompts and problem order, downweighted truncated answers and lowered sampling temperature. Finally, we held 192 answers fixed and changed only the loss for one update. OPD produced answers **34 tokens longer** on average than GRPO; the accuracy difference remained uncertain. [OPD attempts and outcomes](results/opd/experiments.md)

Run `python -B scripts/check_results.py` to verify file hashes and rebuild the totals. Checkpoints were selected on validation data. The code total includes our internal standard-input subset of LiveCodeBench. [Evaluation protocol](results/math/benchmark/protocol.json) · [Reproduction notes](docs/reproduction.md) · [Source records](results/provenance.json)
