# RAFE 与 FPO++ 最佳模型的独立专家场景对比

搜索起点固定为10000，默认选择100个专家能成功完成的场景，统一放到原共享池专家组最前面，之后两种方法按同一顺序回放。收集阶段不加载被测模型，不根据 RAFE 或 FPO++ 的胜负筛选或替换。

已核对两份训练配置：RAFE `rafe_1112_seed0` 与 FPO++ `0428_tuned_clipped_1104_seed0` 的 RL 搜索起点均为100000，随后种子递增。共同的0428预训练数据 `place_empty_cup/demo_messy_ur5/seed.txt` 包含50个种子，范围1–55。默认候选搜索范围为 `[10000,20000)`，与演示数据及两边RL训练范围分开；脚本还检查 FPO++ 保存的实际训练 seeds。

只使用原共享池 `/media/Elements1/ljj/ManiFlow/outputs/eval_scene_seeds.json` 的 `place_empty_cup/demo_messy_ur5/expert` 组，不新建种子池文件。收集完成后，组内顺序为 `[未见过的专家场景…, 旧专家场景…]`，去重并保留旧场景相对顺序，其他任务或模式分组不变。后续默认评估直接读取前100个，即这批未见场景。

收集进度也保存到同一专家组的 `unseen_prefix` 元数据中；中断后可以恢复。收集未完成时，公开的 `scenes` 顺序保持原状；达到目标后用文件锁和原子写入统一发布新前缀。应在没有其他评估读取该专家组时执行这次调整，避免正在运行的评估跨用调整前后的顺序。历史报告保存了当时的实际种子，不会被改写。

在仓库根目录执行：

```bash
conda activate maniflow
python RoboTwin/policy/FPOpp/analysis/compare_best_unseen.py --gpu 0 --episodes 100
```

脚本依次评估：

- RAFE：`/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-reinflow_rl_pointcloud_robotwin2_expert_interp-rafe_1112_seed0/checkpoints/best.ckpt`
- FPO++：`/media/Elements1/ljj/ManiFlow/outputs/place_empty_cup-fpopp-0428_tuned_clipped_1104_seed0/checkpoints/best.ckpt`

两份best均为此前各自验证选出的第40轮模型。保留各方法自身的推理方式，不用新池重新挑checkpoint。RAFE `best.ckpt` 是部署Flow模型；如需评估带学习噪声的完整PPO actor，应另设协议和部署入口。

脚本先执行专家场景收集和前置，再执行以上两次评估。仅收集和前置、不评估模型时，追加 `--collect-only`。正式运行前可加 `--dry-run` 查看模型路径、种子隔离检查和完整参数，不创建仿真或修改原池。`--rafe-run`、`--fpopp-run` 可切换实验，脚本会重新核对对应配置与记录。

输出到外置盘新的 `comparison_rafe_fpopp_best_unseen_10000_时间戳/`：

```text
comparison_plan.json
collect.log
rafe.log
fpopp.log
rafe_best/eval_results/epoch_40/   # RAFE报告和视频
fpopp_best/eval_results/epoch_40/  # FPO++报告和视频
comparison.json                  # 全部场景总成功率、差值、逐类种子
per_seed.csv                     # 两模型逐场景成功/失败
```

`comparison.json` 的 `case_seeds.rafe_only` 给出 RAFE成功、FPO++失败的案例，`fpopp_only` 列出相反案例；所有场景均保留在整体成功率中。这些子集适合展示和分析行为差异，不单独充当总体性能测试集。

若事先决定评估500个场景，将 `--episodes 500` 用于两边；收集器会先把独立前缀扩展至500个，旧专家场景顺延，仍复用原文件。不要根据中途胜负更换搜索起点或删除场景。

公共评估器增加了可选的 `--eval_start_seed`，以支持小于原来seed0对应100000的搜索起点；也使RAFE尊重已有的 `--eval_output_dir` 参数，防止新场景报告覆盖原实验结果。不传这两个参数时维持原行为。
