# 训练与评测

## 数据与起点

主实验使用扩展 GRPO 第 80 步的 FP32 模型导出、3,036 道训练候选的 parquet 和 300 道固定验证题的 parquet。选择该起点时，第 60 和 80 步在预先指定的数学与弱领域验证指标上同分，按规则取较晚点。代码 GRPO 从 LowMix SFT 起步。同批 GRPO／OPD 的 SFT75 是从扩展 GRPO80 再做 75 次专项 SFT 得到的另一条分支。[上游实验记录](../results/math/upstream_report.md)

训练候选分为主队列 2,212 题、应用 250 题、函数及预备微积分 284 题、轮换 290 题。每次更新分别选出 18、2、2、2 个有混合奖励的题组。每题正确数来自生成后的二元判分。初始 FP32 权重、分题题序、验证面板和解码预算在五组间一致，实际进入更新的题目随各组在线采样而变化。训练与验证文件的行数及 SHA-256 收录在数据清单中。[数据清单](../results/math/data_manifest.json)

## 还原训练命令

历史环境使用 Linux、Python 3.11、PyTorch 2.6、Transformers 4.51.3、vLLM 0.8.5、verl 0.4.1 和 Ray 2.46.0。V100 运行依赖该环境中的 FP16、SDPA 与 vLLM V0 / XFormers 适配。这份源码副本没有打包原 conda 环境。独立查看结果只需 Python 标准库。

下面的命令打印一组实验的参数。换成 `fixed8`、`four_then_eight`、`token`、`overlong`、`both` 中的任一项可查看对应配置。示例路径需要替换为本机实际文件。

```bash
python scripts/run_math.py four_then_eight \
  --model /path/to/expanded-grpo80-fp32 \
  --train /path/to/train_replay.parquet \
  --validation /path/to/validation_300.parquet \
  --output /path/to/new-run
```

在已配置的 Linux 三卡环境中，附加 `--execute` 会核验两个 parquet 的历史哈希并启动训练。预览不需要权重和题库。模型参数、训练输入和历史 V100 环境由运行者提供。五组配置保留实际启动时的采样种子、GPU 数、优化器和 Hydra 覆盖项。[配置](../configs)

## 八项评测

每个检查点作答 3,431 题，FP16、贪心、temperature 0、top-p 1、关闭 thinking。GSM8K、MATH-500、MBPP、HumanEval 与内部 LCB 的上限为 2,048 个输出 token，AMC23 和 AIME24/25 为 4,096；上下文上限 6,144。MBPP 提供测试函数签名与初始化代码。LCB-stdin-12-lite 包含 374 道标准输入输出题。八榜汇总按题数加总，数学五项中 GSM8K 占 1,319/1,919。LowMix 使用历史四卡实测，本轮六个训练检查点和官方参照使用三卡，已逐题核对输入及预算。[冻结评测协议](../results/math/benchmark/protocol.json)

独立检查评测输入时，将协议列出的八份文件放入仓库下相应的 `data/benchmarks/` 路径，运行下列命令，再将输出的文件哈希与冻结协议比对。去掉 `--dry-run` 会使用模型、tokenizer 和三张 GPU 进行推理；输出目录须为新路径。代码回答由受限子进程执行，复跑代码评测时应使用隔离的执行环境。

```bash
MOPD_CHECKPOINT_ROLE=validation-selected python evaluation/evaluate_shared_pool_3gpu.py \
  --model /path/to/hf-checkpoint --tokenizer /path/to/student-tokenizer \
  --output-dir /path/to/new-evaluation --dry-run
```

## H20 代码自蒸馏

从仓库根目录执行以下命令。第一条只用 Python 标准库，根据四个模型的联合通过状态重算结果并复核验证选点。第二条用 PyTorch 在 CPU 上运行微型模型测试，覆盖教师提示、回答位置、尾部概率、分块梯度和教师滑动平均更新。

```bash
python -B scripts/check_opsd.py
python -B controls/opsd/test_update.py
```

[核心模块](../controls/opsd/update.py)提取了 D16 的单批更新逻辑。接入自己的训练循环时，调用方提供两个独立的 FP32 模型、AdamW、学生采样器和隔离判题器。先由 `reference_for_screen` 从四答中选出候选解，执行全套训练测试复验。每步重新采样，按题调用 `make_examples`。传入的 `render` 使用学生模板、关闭 thinking 并返回含生成提示的 token ID 序列。将四题的有效回答合在一起，调用一次 `update`。学生原始回答保留结束符，模型使用零 dropout。上游采样器应标记复读和触顶，并向判题器提交生成程序。

历史实验的批次设置和指标见[训练记录](../results/opsd/training.json)。D 组完整计划为 64 步，验证选择了追加第 16 步。选中的 D16 仅用到该阶段前 64 题。公开模块不含权重、原始训练题、执行服务或集群调度，CPU 测试只验证实现。H20 表按同一环境重测，V100 的 FP16 数字保留在独立的[历史记录](../results/code/README.md)中。

## 追溯文件

来源清单同时记录归档文件和发布文件的 SHA-256。路径前缀 `project/`、`storage/`、`archive/`、`local/` 分别标记远端实验代码、实验存储、同级归档、本地分析快照。训练入口的机器路径已改为可传入参数，统计文件中的归档路径已改为逻辑名称。图表、统计回执和专题报告位于同一结果目录。
