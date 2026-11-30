# 第三方代码

训练端基于 verl 0.4.1。带有 ByteDance 等上游版权头的 trainer、worker、actor、rollout 和 main 文件保留原声明。项目在这些实现上加入分队列采样、四补八、预算停止、参数更新探针和 DAPO 损失实验。上游代码随附 Apache License 2.0。[verl 许可全文](verl-LICENSE.txt)

项目使用 Qwen3 模型，并在 GSM8K、MATH-500、AMC23、AIME24、AIME25、MBPP、HumanEval 及内部整理的 LCB 子集上进行评测。模型权重与题目原文请从各自来源取得。
