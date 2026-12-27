<picture>
  <source media="(max-width: 560px)" srcset="docs/assets/post-training-mobile.svg">
  <img src="docs/assets/post-training.svg" width="100%" alt="Math and code post-training from Qwen3-1.7B-Base · SFT, GRPO, OPD, OPSD">
</picture>

<p align="center">
  <a href="README.md">中文</a> · <strong>English</strong>
  &nbsp; / &nbsp;
  <a href="docs/reproduction.md">Guide</a> · <a href="results/opd/experiments.md">OPD Diagnosis</a> · <a href="results/opsd/README.en.md">OPSD Details</a> · <a href="controls/opsd/update.py">Core Code</a>
</p>

End-to-end post-training from **Qwen3-1.7B-Base** (SFT, GRPO, OPD, OPSD on verl + Ray + FSDP + vLLM) across 3,431 tasks on eight benchmarks:

- **Math GRPO**: **1,418 / 1,919**, lifting GSM8K to **82.9%** (+2.8 pp over official) and matching the official post-trained total (1,420).
- **Code GRPO**: **695 / 1,512**—**+62 tasks** ahead of official Qwen3-1.7B (633), lifting HumanEval from **47.6% to 57.9%**.
- **Code OPSD**: 1.7B EMA self-distillation with execution feedback cuts truncations (**48 → 40**) and adds **+14 net passes** with zero inference overhead.

## Results

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/results-mobile.svg">
  <img src="docs/assets/results.svg" width="100%" alt="Base → SFT v2.2 → LowMix SFT. Math GRPO 1,150 → 1,418, Code GRPO 591 → 695, Code OPSD 675 → 689.">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/grpo-results-mobile.svg">
  <img src="docs/assets/grpo-results.svg" width="100%" alt="Eight-benchmark comparison: Math GRPO 1,418 (GSM8K 82.9%), Code GRPO 695 (+62 over official).">
</picture>

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opsd-results-mobile.svg">
  <img src="docs/assets/opsd-results.svg" width="100%" alt="Code OPSD across 1,512 tasks: total solved 675 → 689 (+14), mean length 213.1 → 204.0, capped 48 → 40.">
</picture>

[Full eight-benchmark chart](results/math/benchmark/benchmark_with_upstream.png) · [OPSD details](results/opsd/README.en.md) · [Matched outcomes](results/opsd/benchmark.json)

## OPD Diagnosis and Key Methods

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/opd-diagnosis-mobile.svg">
  <img src="docs/assets/opd-diagnosis.svg" width="100%" alt="14B external OPD collapse diagnosis and 48-task error prefix probe: strict pass drops 129 to 63 while capped outputs jump 30 to 174; EOS probability collapses 90.2% to 11.3%; 20% wrong-prefix recovery reaches 35/48 with reference solution and 33/48 with solution plus error vs. 11/48 error only.">
</picture>

- **Data Screening & 10.1× Parallel Sandbox**: positive/negative verification curates **7,753** coding tasks; 16 Bubblewrap sandboxes cut 256-program replay from 533.1 s to **52.7 s**. [Data & grading](results/code/cleaning.md) · [Adaptive 4→8 study](results/math/GRPO80_FINAL_REPORT.md)
- **Diagnosing 14B External OPD Collapse**: external distillation collapsed EOS probability from 90.2% to **11.3%**, while token-mean weighting let truncated rollouts dominate updates. [OPD log](results/opd/experiments.md) · [Single-step comparison](results/opd/README.md)
- **Execution-Guided OPSD**: an EMA 1.7B self-teacher conditioned primarily on passing solutions (with response-mean weighting and truncation filtering) suppresses run-on outputs and adds +14 passes. [PyTorch code](controls/opsd/update.py) · [Feedback selection](results/opsd/feedback.svg)

## Verify Locally

```bash
cd scripts && python -B check_results.py
```

[Reproduction guide](docs/reproduction.md) · [Training](scripts/run_math.py) · [Evaluation](evaluation/evaluate_shared_pool_3gpu.py)
