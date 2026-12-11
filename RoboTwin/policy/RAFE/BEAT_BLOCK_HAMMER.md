# 在 beat_block_hammer 上测试 RAFE

当前任务为 `RoboTwin/envs/beat_block_hammer.py`。锤子初始固定，木块随机出现在
左右两侧；专家根据木块 X 坐标选择左/右臂，抓锤、抬起约 7 cm，再把锤头放到
木块上。木块是静态物体。成功要求锤头 functional point 0 与木块 functional
point 1 的 X、Y 误差分别小于 2 cm，且锤子和木块存在接触。任务没有速度、
冲击力或木块位移要求。每个 episode 最多执行 400 条动作指令。

原 RL wrapper 已支持 PPO、成功奖励、控制惩罚和动作块累计奖励，但只有
`place_empty_cup` 的几何进度 fallback；锤子任务原先没有稠密进度。
`ManiFlow/maniflow/env/robotwin/block_hammer_beat.py` 属于旧版任务，不能用来
替代当前任务。新增奖励放在 RAFE 自己的 wrapper 中。

奖励按启动时的 `task_name` 自动选择：任务已有的 `stage_reward()` 优先使用；
没有该 hook 时，`beat_block_hammer` 使用独立的锤子奖励，`place_empty_cup`
继续使用原 `_place_empty_cup_progress_value()`，其他任务保留原有行为。
`sparse_success` 仍统一使用原稀疏成功奖励。切换任务时无需覆盖任何奖励函数。

## 奖励

`beat_block_hammer_reward.py` 从当前物理状态读取以下分数：

| 分数 | 计算与范围 | 权重 |
|---|---|---|
| reach | TCP 到锤柄标记点的 `1-tanh(distance / 0.10)` | 0.10 |
| grasp | 夹爪闭合程度 ×（0.25 × 锤柄接近度 + 0.75 × held） | 0.15 |
| lift | held × 相对于本 episode 初始锤柄高度的抬升比例，7 cm 封顶 | 0.15 |
| alignment | held × `1-tanh(锤头到目标 XY 距离 / 0.10)` | 0.25 |
| strike | alignment × `1-tanh(锤头到目标 Z 距离 / 0.04)` | 0.35 |

五项加权得到 `Φ ∈ [0,1]`。`held` 要求所选臂至少两个夹爪指垫接触锤子，且
夹爪 opening 小于 0.8；UR5 两个机械臂的链接名相同，因此按实际 Entity 身份
区分左右臂。接触按当前状态重新判断，松手后失去搬运分数。接近度在 4 cm
尺度上平滑衰减，闭合程度为 `clip((0.8-opening)/0.6, 0, 1)`。
成功时 `Φ=1`，最终是否成功完全使用原任务的 `eval_success`。

默认 `ant_style` 每条实际执行的动作指令给出：

```text
r = (Φ_after - Φ_before)
    + 1.5 × 首次成功
    - 0.001 × mean((目标 qpos - 上一次观测的 qpos)²)
```

wrapper 按原实现对动作块内各条指令的奖励求和。停留在同一状态不增加进度
奖励，回退产生负进度；reset 重新记录初始高度和初始 `Φ`。
不惩罚正常的夹爪/锤子、锤子/木块接触。这里沿用现有的进度差分与 PPO 折扣
约定，不声称具有理论上的策略不变性。

`stage_delta` 也能使用该进度，但仅返回 `ΔΦ`；`sparse_success` 保留原来的
首次成功 +1。设 `rl.reward.use_task_progress_fallback=false` 可关闭任务稠密进度。
几何尺度可通过 `rl.env.task_reward.*` 调整。

每个动作块的 `info.task_progress` 包含所选臂、五项分数、夹持状态、接触数和
距离。训练 JSONL/W&B 记录 `rollout/task/{progress,reach,grasp,held,lift,alignment,strike}_mean`
及距离、接触数均值，便于区分未抓住、掉锤和对准失败。这些是动作块末端状态的
均值；`reward_forward_sum`、`reward_success_sum` 等仍是实际奖励的累计值。

## 本机已有资源

- 专家数据：`/media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr`。
  50 个 episode、3292 帧，点云 `[1024,6]`，state/action 为 14 维。
- 预训练：`/media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt`。
  已验证能严格加载到当前无动作参考的 RAFE。
- 评估库：`/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_fixedlight_1030.json`，
  `beat_block_hammer/demo_messy_ur5/expert` 组含 100 个场景，首个 seed 为 100001。
  已离线重建当前评估参数并核对其环境指纹匹配。

`eval_scene_seeds.json` 也有同名任务组，但其指纹与当前固定灯光配置不匹配；
本任务 preset 和专用启动脚本使用上面的 `fixedlight_1030` 库。基线和 RAFE
都应使用该文件中的同一组场景。不要把另一份库的成功率直接作为本实验基线。
新机器上应提供同样的数据、checkpoint 和种子库，或显式指定新路径并建立新的
评估 cohort。首次实验建议固定一个 checkpoint 文件，之后不要覆盖它。

## 检查与运行

下面均从 `RoboTwin/policy/RAFE` 运行：

```bash
export PYTHON_BIN=/opt/shared/Prog/anaconda3/envs/maniflow/bin/python

# CPU 奖励与 wrapper 检查，无需启动物理场景。
$PYTHON_BIN -m unittest discover -s checks -p 'test_beat_block_hammer.py' -v

# 真实权重和真实示范的完整 10 步噪声监督、梯度隔离与动作采样检查。
$PYTHON_BIN scripts/check_expert_interpolation.py \
  --checkpoint /media/Elements1/ljj/ManiFlow/outputs/beat_block_hammer-maniflow_pointcloud_policy_robotwin2-baseline_1031_seed0/checkpoints/latest.ckpt \
  --dataset /media/Elements1/ljj/ManiFlow/data/dataset/beat_block_hammer-demo_messy_ur5-50.zarr \
  --task beat_block_hammer --setting demo_messy_ur5 --device cpu --all-steps

# 需要可用的 GPU、Vulkan 和 Curobo；只保持关节，验证 reset、物理、观测、奖励。
CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$PWD/scripts/nvidia_icd.json" \
CUROBO_TORCH_COMPILE=0 CUROBO_TORCH_COMPILE_DISABLE=1 \
$PYTHON_BIN scripts/check_rl_simulation.py \
  --config-name reinflow_rl_pointcloud_robotwin2_beat_block_hammer \
  --backend serial --n-envs 1 --steps 2 \
  --output /tmp/beat_block_hammer_simulation.json
```

CPU 检查能验证奖励逻辑和策略更新；保持关节的仿真检查不验证完整抓取轨迹。
开始长训练前应查看短 rollout 的 `held`/接触数和视频，确认当前夹爪确实产生
预期的指垫接触；尺度和接触门槛仍需真实仿真校验。

开始 RAFE 微调，默认 100 轮 PPO、4 个环境、每 20 轮评估并选择 `best.ckpt`：

```bash
bash scripts/train_beat_block_hammer.sh rafe-hammer 0 0 logging.mode=disabled
```

参数依次是实验后缀、训练 seed、GPU，后面追加 Hydra overrides。专用配置为
`reinflow_rl_pointcloud_robotwin2_beat_block_hammer.yaml`，继承当前 RAFE 的
expert-interpolation 配置，算法、噪声监督和 PPO 预算保持原默认值。
`RAFE_PRETRAINED_CHECKPOINT=/absolute/model.ckpt` 可替换初始权重，
`rl.noise_guidance.dataset_path=/absolute/dataset.zarr` 可替换专家数据。
输出路径仍由 `RAFE_OUTPUT_ROOT` / `RAFE_RUN_DIR` 控制。

短训练检查可追加：

```bash
bash scripts/train_beat_block_hammer.sh hammer-smoke 0 0 \
  logging.mode=disabled rl.resume=false \
  rl.ppo.num_iterations=1 rl.ppo.critic_warmup_iterations=0 \
  rl.rollout.n_envs=1 rl.rollout.n_steps=4 rl.ppo.batch_size=4 \
  rl.eval.enabled=false
```

训练后的独立评估会复用相同的 100 个专家场景：

```bash
TRAIN=false EVAL=true EVAL_CKPT_TAG=best \
bash scripts/train_beat_block_hammer.sh rafe-hammer 0 0
```

先评估预训练基线也应使用同一个 cohort。从 `RoboTwin` 目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 VK_ICD_FILENAMES="$PWD/policy/ManiFlow/scripts/nvidia_icd.json" \
$PYTHON_BIN script/eval_policy.py --config policy/ManiFlow/deploy_policy.yml --overrides \
  --config_name maniflow_pointcloud_policy_robotwin2 \
  --task_name beat_block_hammer --task_config demo_messy_ur5 \
  --ckpt_setting demo_messy_ur5 --expert_data_num 50 \
  --training_seed 0 --seed 0 --policy_name ManiFlow \
  --addition_info baseline_1031 --alg_name maniflow_pointcloud_policy_robotwin2 \
  --ckpt_tag latest --eval_scene_selection expert --eval_num_episodes 100 \
  --eval_scene_seed_file /media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds_fixedlight_1030.json
```

正式比较固定同一预训练权重、奖励、评估库和交互预算，至少报告多个训练 seed 的
导出 Actor 成功率及其均值/波动，同时保留按环境步数计算的学习曲线。训练中的
含噪成功率与导出 Actor 成功率分别记录，不能互相替代。若进行 Fixed/PPO-sigma
消融，使用 README 中对应算法配置，并显式带上这里的任务名、奖励和评估设置；
不要同时改变奖励或 cohort。

本次本机验证：11 项任务奖励与 wrapper CPU 检查通过，包含旧任务奖励和任务切换回归；真实专家数据及 checkpoint 的 10 步 NLL 更新
和采样通过，执行动作 `[1,15,14]`、完整去噪链 `[1,11,16,14]`。另外在无渲染的
SAPIEN CPU 场景中确认了 WSG 两个指垫链接存在、真实接触返回的 Entity 身份可
用于匹配。当前 `torch.cuda.is_available()` 为 false，`nvidia-smi` 无法连接驱动，
因此尚未运行完整带相机/Curobo 的仿真训练，也没有产生新的成功率结论。
