# lift_pot 的 RL 微调

任务实现为 `RoboTwin/envs/lift_pot.py`。双臂分别接近锅两侧的把手、闭爪并抬起。
原任务成功判定保持不变，必须同时满足：

- 锅的世界坐标高度严格大于 0.82 m；
- 左、右 TCP 分别距离 contact point 0、1 小于 0.03 m；
- 锅局部 Z 轴与世界 Z 轴的点积大于 0.8。

当前共享步数配置已由用户设为 `lift_pot: 200`，RL 和公共评估均沿用这个上限。
奖励不会改变成功判定，也不增加基于奖励的终止条件。

## 奖励与任务分派

新增的 NumPy 奖励类为
`ManiFlow/maniflow/env/robotwin/lift_pot_reward.py:LiftPotReward`。
RAFE 的 `RoboTwinRLEnv` 仅在 `task_name=lift_pot`、启用 task progress fallback
并采用稠密模式时构造它。杯子和锤子继续使用各自的奖励；原 `policy/ManiFlow`
环境未修改。任务原有的 `stage_reward()` 仍然优先使用。

左右手各自获得接近和姿态对准进度，取两臂均值。接近得分为 `1 - tanh(d / reach_scale)`，
对准得分为夹爪开合轴与把手标注轴点积的绝对值，并用把手距离衰减。

1. 各手 TCP 到对应把手距离不超过 3 cm，开合轴偏差不超过 45°，且相对位移每个执行步不超过
   2.5 cm。两手分别满足条件连续 2 步且开度均至少为 0.45 后，记为双手就绪。
2. 就绪后记录每只夹爪开度首次低于 0.45 的执行步。两侧相差不超过 3 步时计入同步闭爪进度。
   每只手的夹持进度各由一半就绪后的闭合程度与一半稳定接触组成。夹持进度取两侧均值。
3. 开度不超过 0.25 时，检查该手指爪与锅的接触点是否落在对应把手 4.5 cm 内并带有接触冲量。
   两侧各连续保持 2 步接触和对准条件后，抬升进度为归一化相对高度乘以锅的竖直程度。

```text
Φ = 0.30 * reach + 0.10 * alignment + 0.10 * both_ready
    + 0.10 * synchronized_close + 0.15 * grasp + 0.35 * lift
```

官方 `eval_success=true` 时 `Φ` 置为 1。抬升进度以当前双侧稳定接触为条件，
迟到的一侧重新抓稳后可以继续获得抬升进度。

默认每条实际动作指令的奖励沿用现有 `ant_style`：

```text
r = (Φ_after - Φ_before)
    + 1.5 * first_success
    - 0.001 * mean((commanded_qpos - previous_observed_qpos)^2)
```

每个动作块对实际执行部分求和。停留不给进度增量，回退产生负进度，reset
重建初始高度与初始进度。正常的夹爪/把手、锅/桌面接触不另加接触惩罚。
`sparse_success` 保留首次成功 +1；`stage_delta` 返回 `ΔΦ`。
`rl.reward.use_task_progress_fallback=false` 可关闭此任务的稠密进度。

几何和时间窗口参数在专用配置的 `rl.env.task_reward` 下。抬升高度按每个场景起始高度到
`target_height=0.83` m 归一化，分母至少为 `min_lift_height=0.02` m。

RAFE 和 ReinFlow 的专用配置通过 `rl.action_smoothness.coeff=0.05` 开启 Actor 平滑损失。
确定性去噪动作块复用 BC anchor 的计算，在实际动作窗口内对 12 个归一化手臂关节目标
取二阶差分均方，夹爪的两个维度继续由任务奖励和 BC anchor 训练。
FPO++ 的 `configs/fpopp_lift_pot.yaml` 复用上述环境奖励。

`rollout/task/` 记录动作块末端的左右 `ready`、`contact`、`hold` 及
`both_ready`、`synchronized_close`、`dual_hold`、`unilateral_lift` 等均值。
`loss/action_smoothness_loss` 记录未加权的动作块二阶差分均方。

## 配置、数据和场景

专用配置：`ManiFlow/maniflow/config/reinflow_rl_pointcloud_robotwin2_lift_pot.yaml`。

- 预训练：`/media/Elements1/ljj/ManiFlow/outputs/lift_pot-maniflow_pointcloud_policy_robotwin2-baseline_1116_seed0/checkpoints/latest.ckpt`。
- 专家数据：`/media/Elements1/ljj/ManiFlow/data/dataset/lift_pot-demo_messy_ur5-50.zarr`，
  50 个 episode、3961 帧、14 维状态/动作、`[1024,6]` 点云。
- 评估：`/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json` 中的
  `lift_pot/demo_messy_ur5/expert` 组，与现有 ManiFlow 基线使用相同的 100 个场景。
- RL 训练 seed 0 从 1000000 开始，其他训练 seed 使用
  `1000000 * (1 + training.seed)`；并行环境的 seed stride 为 10000。
  训练与现有约 100000 开始的评估场景分开。基础 rollout 的 `start_seed=null`
  仍保留旧任务原来的 seed 选择方式。
- 设置 `rl.rollout.training_scene_count=500` 时，使用共享种子库
  `training_cohorts["lift_pot/demo_messy_ur5/expert"]` 中的 500 个专家预筛场景。
  4 个 worker 各分到 125 个不同 seed，各自无放回遍历并在遍历完后重新洗牌。
  每次 reset 直接恢复对应场景，`rollout/scene_pool/reset_counts` 记录该轮初始化次数。
  阶段评估后继续原采样位置，RL checkpoint 同时保存 worker 游标供续训。

默认沿用 RAFE 的 100 轮 PPO、4 个环境、每轮每环境 64 个动作块、4 轮 Critic
warmup、Actor LR `3e-6`、BC anchor、每轮 4 次专家 NLL 噪声更新。
低成功率降权与零奖励降权关闭；Critic warmup 仍保留。每 20 轮及最后一轮评估
100 个专家场景，按导出 Flow Actor 成功率保存 `best.ckpt`。
比较各方法时，统一使用 200 步上限；其他步数上限的历史分数单独记录。

## 运行

从 `RoboTwin/policy/RAFE` 执行。第三个位置参数是 GPU 编号：

```bash
export PYTHON_BIN=/opt/shared/Prog/anaconda3/envs/maniflow/bin/python

# 正式 RAFE 训练；GPU 0。
bash scripts/train_lift_pot.sh rafe-pot 0 0 logging.mode=disabled

# 续训：实验名、训练 seed 保持一致；示例换到 GPU 1。
bash scripts/train_lift_pot.sh rafe-pot 0 1 logging.mode=disabled rl.resume=true

# 独立评估最佳导出 Actor，使用同一组 100 个场景。
TRAIN=false EVAL=true EVAL_CKPT_TAG=best \
bash scripts/train_lift_pot.sh rafe-pot 0 0
```

脚本自动读取本任务的预训练文件，`RAFE_PRETRAINED_CHECKPOINT` 可显式替换它。
`RAFE_OUTPUT_ROOT`、`RAFE_RUN_DIR` 沿用现有输出路径规则。
默认输出为 `<RAFE_OUTPUT_ROOT>/lift_pot-reinflow_rl_pointcloud_robotwin2_lift_pot-rafe-pot_seed0/`。
新实验若要禁用自动续训，追加 `rl.resume=false rl.resume_path=null` 并使用新实验名。

### 固定 500 个专家训练场景

初次预筛命令从保留的 2,188 个旧候选出发。必要时继续扫描从 1040000 开始的候选。
专家结果缓存在训练环境的 seed cache 中。满 500 个通过后，脚本一次写入共享种子库。

```bash
CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$PWD/scripts/nvidia_icd.json" \
CUROBO_TORCH_COMPILE=0 CUROBO_TORCH_COMPILE_DISABLE=1 \
"$PYTHON_BIN" scripts/prevalidate_rl_seeds.py \
  --config-name reinflow_rl_pointcloud_robotwin2_lift_pot \
  --task-name lift_pot --task-config demo_messy_ur5 --mode expert \
  --candidate-file /home/ljj/code/Robotwin2/analysis/lift_pot_degradation_20261118/lift_pot_cheap_candidates.json \
  --start-seed 1040000 --count 4000 --workers 8 --accepted-count 500 \
  --training-bank /media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json

bash scripts/train_lift_pot.sh rafe-pot-expert500 0 0 \
  logging.mode=disabled rl.resume=false rl.rollout.training_scene_count=500
```

续训使用同一实验名、`training.seed` 和 worker 数，保留 `rl.rollout.training_scene_count=500`，
设置 `rl.resume=true`。

### 20 轮调参试训

`--trial` 加载独立的 `reinflow_rl_pointcloud_robotwin2_lift_pot_trial.yaml`。
两档 Actor 学习率从同一份 ManiFlow 权重和训练 seed 0 开始，复用 500 个专家训练场景。

```bash
bash scripts/train_lift_pot.sh --trial rafe-pot-trial-lr3e-6 0 0 \
  logging.mode=disabled rl.ppo.actor_lr=3e-6

bash scripts/train_lift_pot.sh --trial rafe-pot-trial-lr1e-6 0 1 \
  logging.mode=disabled rl.ppo.actor_lr=1e-6
```

第 5、10、15 轮各评估完整专家组中的前 10 个场景。第 20 轮评估全部 100 个场景，
并用其中前 10 个场景的结果补齐小评估曲线，只执行一次评估。小评估记录在
`metrics.jsonl` 的 `eval/quick_success_rate`，完整评估记录在 `eval/success_rate`，
由完整评估决定 `best.ckpt`。

### ReinFlow

复用此前放杯子 `reinflow_mlp0428_1112` 的 ReinFlow 配置：

```bash
bash scripts/train_lift_pot.sh reinflow-pot-expert500 0 0 \
  logging.mode=disabled rl.resume=false rl.resume_path=null \
  rl.rollout.training_scene_count=500 \
  rl.noise_guidance.enabled=false rl.noise_guidance.mode=none \
  rl.actor.noise_head_type=fixed rl.actor.noise_backbone=mlp \
  rl.actor.action_conditioned_noise=false \
  rl.actor.min_logprob_denoising_std=0.003 \
  rl.actor.max_logprob_denoising_std=0.06 rl.ppo.noise_lr=3e-6
```

这里 `fixed` 是观测/时间 MLP 的旧配置名称，sigma 仍由 PPO 学习。任务奖励、
预训练起点、500 个训练 seed、环境步数和评估场景与固定池 RAFE 一致。

## 检查

零更新回放对照使用原始 ManiFlow 权重，在固定专家场景和训练候选场景中配对测试逐步探索噪声。

```bash
CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$PWD/scripts/nvidia_icd.json" \
CUROBO_TORCH_COMPILE=0 CUROBO_TORCH_COMPILE_DISABLE=1 \
"$PYTHON_BIN" analysis/eval_lift_pot_zero_update.py \
  --episodes 20 --output /tmp/lift_pot_zero_update_20.json
```

```bash
# CPU 奖励、任务切换、seed 配置和既有功能回归。
$PYTHON_BIN -m unittest discover -s checks -v

# 真实 checkpoint/数据的 CPU 专家 NLL 更新与采样，不创建物理场景。
$PYTHON_BIN scripts/check_expert_interpolation.py \
  --config-name reinflow_rl_pointcloud_robotwin2_lift_pot \
  --checkpoint /media/Elements1/ljj/ManiFlow/outputs/lift_pot-maniflow_pointcloud_policy_robotwin2-baseline_1116_seed0/checkpoints/latest.ckpt \
  --dataset /media/Elements1/ljj/ManiFlow/data/dataset/lift_pot-demo_messy_ur5-50.zarr \
  --task lift_pot --setting demo_messy_ur5 --device cpu --all-steps

# GPU 可用时检查真实环境 reset、观测、奖励及关节保持。
CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$PWD/scripts/nvidia_icd.json" \
CUROBO_TORCH_COMPILE=0 CUROBO_TORCH_COMPILE_DISABLE=1 \
$PYTHON_BIN scripts/check_rl_simulation.py \
  --config-name reinflow_rl_pointcloud_robotwin2_lift_pot \
  --backend serial --n-envs 1 --steps 2 --output /tmp/lift_pot_simulation.json
```

关节保持只验证环境连通，不验证完整双臂抓取。长训练前可使用新实验名加
`rl.ppo.num_iterations=1 rl.ppo.critic_warmup_iterations=0 rl.rollout.n_envs=1
rl.rollout.n_steps=4 rl.ppo.batch_size=4 rl.eval.enabled=false rl.resume=false`
做短训练；检查左右把手距离、grasp、lift、upright 与视频是否一致。

本次阶段奖励验证通过了 39 项 RAFE 检查和 37 项 FPO++ 检查。CPU PhysX 小场景
验证了同名指爪的左右接触判定。真实 `lift_pot` 预训练 checkpoint 和专家观测通过了一次
带平滑损失的 CPU PPO 更新。共享库中的 500 个训练种子通过环境指纹校验，评估组包含
100 个种子。完整 RoboTwin 仿真检查需要当前会话可用的 CUDA 设备。
