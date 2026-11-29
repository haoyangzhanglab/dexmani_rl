# DexMani RL

## 项目简介

DexMani RL 在 dexmani_sim 的 xArm7 + XHand 仿真中研究灵巧手 FlowMatch 策略的后训练。四种方法从预训练的行为克隆（BC）checkpoint 出发，在相同任务和测试 seed 上比较原始 BC 策略与后训练策略的成功率。

## 后训练策略

- [Steering Your Diffusion Policy with Latent Space Reinforcement Learning](https://diffusion-steering.github.io/)
- [RFS: Reinforcement Learning with Residual Flow Steering for Dexterous Manipulation](https://weirdlabuw.github.io/rfs/)
- [RoboFFT: Finetuning Generative Robot Policy via Online Reinforcement Learning with Forward Process](https://student-of-holmes.github.io/RoboFFT/)
- [BORA: Bridging Offline Reinforcement Learning and Online Residual Adaptation for Real-World Dexterous VLA Models](https://chenzhongxi-sjtu.github.io/BORA/bora_results.html)

本地实验采用 DSRL-NA、基于视觉特征的 RFS-PPO、RoboFFT-F 和 BORA v2 双残差自主仿真。BORA 的完整动作窗口按论文式（1）使用相邻控制帧估值。[BORA 论文对时间轴的说明](https://arxiv.org/html/2605.30226v3#S3.SS1)

## 项目架构

| 位置 | 职责 |
| --- | --- |
| [dexmani_rl/configs/algorithms/](dexmani_rl/configs/algorithms/) | 四种方法的默认实验配方 |
| [dexmani_rl/algorithms/](dexmani_rl/algorithms/) | 各方法的算法、训练、评估与专属数据。DSRL 管理转移回放，BORA 管理示教与在线采集 |
| [dexmani_rl/policies/flowmatch/](dexmani_rl/policies/flowmatch/) | FlowMatch 模型、BC 权重加载，以及训练和推理共用的动作适配器 |
| [dexmani_rl/envs/](dexmani_rl/envs/) | 仿真采样、观测历史和物理动作转换 |
| [dexmani_rl/evaluation/](dexmani_rl/evaluation/) | 按 seed 配对的 rollout 和统计 |

## 安装

在 Python 3.10 的 policy 环境中，从仓库根目录执行：

~~~bash
python -m pip install -e .
~~~

FlowMatch 的点云编码使用 PyTorch3D 的 FPS 和 kNN 算子。仿真训练和评估还需要 dexmani_sim，以及与 BC checkpoint 匹配的任务资产和 seed 池。

## 常用命令

从仓库根目录运行，使用已安装 dexmani_sim、任务资产及评估 seed 池的 policy 环境。将 BC 换成实际权重路径，ALG 可选 dsrl、rfs、robofft 或 bora。每次运行使用新的输出路径。

~~~bash
conda activate policy
BC=/path/to/bc.pt
ALG=rfs

# 按配方预算训练，保存 last.pt 和 resume.pt
python -m dexmani_rl.algorithms.${ALG}.train --checkpoint "$BC" --output "runs/$ALG"

# 从中断处的训练快照继续剩余预算
python -m dexmani_rl.algorithms.${ALG}.train --resume "runs/$ALG/resume.pt" --output "runs/${ALG}_resumed"

# 跨方法比较统一使用 last.pt，并跑完同一组 100 个测试 seed
python -m dexmani_rl.algorithms.${ALG}.evaluate --rl-checkpoint "runs/$ALG/last.pt" --episodes 100 --output "runs/${ALG}_eval.json"

# 单独评估原始 BC 权重
python -m dexmani_rl.algorithms.${ALG}.evaluate --checkpoint "$BC" --episodes 100 --output "runs/bc_eval.json"
~~~

BORA 默认读取任务的成功示教，可用 `--demonstrations` 指定含 `episode_*.h5` 的目录。在线阶段由策略自主运行仿真，逐帧记录实际执行的关节目标。历史示教中的接管和恢复标记仍参与奖励计算。

自定义训练参数时，复制对应算法的完整 YAML，通过 `--config` 传入。比较样本效率时分别报告实际控制帧数、动作块数和梯度更新数，BORA 另列离线示教量。
