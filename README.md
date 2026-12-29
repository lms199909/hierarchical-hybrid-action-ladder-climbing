# humanoid-ladder-multimodal-fusion

面向 **人形机器人斜梯抓取** 的 Webots / PyTorch 强化学习工程。当前主线是
**20 个身体舵机 agents、共享参数 actor、中心化 critic 的 MAPPO-style PPO**，并结合
CBAM 图像 tokens、20 节点运动学图、16↔20 空间交叉注意力和因果时序编码。

> 状态（2026-12-25）：代码、实验配置、CIS 工作稿和诊断证据已更新；**20-agent 正式实验尚未得到正结果**。
> 最近一次 10,000-episode seed-0 run 的最终确定性测试为 **0/400**（50 个 checkpoint 共 0/20,000），
> 详见下方“当前实验状态”。不要将历史 AAMAS 稿中的成功率或本次训练中偶发成功当成当前主结果。

## 当前方法：`mappo20_shared`

- 20 个身体关节各为一个 agent；所有 agents 共用 encoder、actor 线性头和中心化 critic。
- 每个 agent 的输入 = 自身关节空间 token（64-d）+ 全局时序上下文（64-d）；
  共享头输出自己的 `mu, sigma`，联合 log-prob 为 20 个 agent 的 log-prob 之和。
- 输入：128×128 灰度图 + 20 个关节角。
- 图像编码：CBAM 卷积编码器 → 全局向量 + 16 个 spatial tokens。
- 状态编码：20 节点全身运动学图（15 条父子边 + 根链 clique，共 25 条无向边）
  → SAGE/GAT → 20 个关节 tokens。
- 空间融合：16 图像 tokens ↔ 20 关节 tokens 双向 cross-attention。
- 时序：20 步历史窗口上的因果 self-attention 和因果跨模态 cross-attention；PPO 更新时重放同一历史前缀。
- 动作：20 维有界残差位置控制。左右成对关节使用镜像符号 `s_i ∈ {-1,+1}`，
  状态输入和输出动作都做规范坐标对齐；目标裁剪到各关节限位内：
  `delta_i = clip(0.2 * s_i * a_i, -0.1, 0.1)`，`target_i = clip(state_i + delta_i, limit_low+1e-4, limit_high-1e-4)`。
- 夹爪仍沿用原抓取装置逻辑；模型参数量 **279,152**。

旧的两标量策略版本（`main_cbam` / `PPO_PPOnet_attention_main_cbam.py` / `RobotRun1.py`）
仍保留在代码中，通过 `LADDER_METHOD=main_cbam` 可切回对照/溯源；不作为当前主方法。
旧的 2-D `single_agent_ppo` 也保留；新主方法对应的同动作空间对照是 `single_agent20`。

## 目录

- `code/core_project/project_Spatiotemporal_attention_mechanism/`
  - `python_scripts/PPO/PPO_PPOnet_multiagent20.py`：20-agent 共享 actor + 中心化 critic；
    另有 `_no_cbam`、`_no_graph`、`_no_temporal`、`_base` 20-agent 消融。
  - `python_scripts/PPO/RobotRun20.py`、`Webots_interfaces.py:Environment.step20`：20 关节执行接口（含限位/镜像安全映射）。
  - `python_scripts/PPO/PPO_episoid_1.py`：主训练入口；默认 `LADDER_METHOD=mappo20_shared`。
  - `python_scripts/PPO/graph_topology.py`：20 节点拓扑与左右镜像符号。
- `experiments/`：协议 JSON、实验计划 CSV、启动脚本 `scripts/run_webots.ps1`、环境文件。
- `tests/test_cis_repairs.py`：合成测试（因果一致性、PPO replay parity、20-agent、镜像对称、目标限位等）。
- `paper/CIS_submission/`：CIS 工作稿源码与参考文献（实验数字仍为 TBD）；`paper/CIS_main_compiled_preview.pdf`。
- `docs/`：当前 CIS 实验计划、相关工作核查、代码审计与诊断证据（`docs/CIS_evidence/`）。

## 启动

```powershell
cd E:\humanoid-ladder-multimodal-fusion
.\experiments\scripts\run_webots.ps1 -Method mappo20_shared -Seed 0
```

短 pilot 可以加 `-MaxEpisodes 50 -CheckpointInterval 50 -NumTestEpisodes 20`。
脚本会设置 `LADDER_METHOD`、`LADDER_RUN_ID`、种子、测试数和 checkpoint 间隔，然后调用 Webots。
训练输出在 `python_scripts/PPO/runs/<run_id>/`（该目录不上传 Git）。

## 当前实验状态（必须如实阅读）

1. **pilot1（旧安全映射）**：`Δθ=clip(0.6a,±0.3)` 导致大量目标越限/无效重试，已停止。
2. **pilot2（降低尺度但未加镜像）**：运行约 105 个有效 episode，无成功，观察到持续扭身；原因是左右镜像关节被同号动作驱动。
3. **镜像安全修正后的 10,000-episode seed-0 run** `mappo20_shared_seed0_envseed0_20261224_104103` 已完成（10,852 次尝试，852 次 invalid，7.9%）：
   - 训练中偶发成功 72/10,000（0.72%），全部是训练噪声下的成功；
   - 确定性测试 **0/20,000**：50 个 checkpoint × 400 个 valid 测试全部为 0；
   - 实际探索 sigma 从约 0.079 增长到约 0.944（由 20 维 Normal entropy 反推）；日志里的 `mean_sigma_shoulder ≈0.081` 只读到了 `log_std_layer.bias`，是误导指标；
   - 有效回合平均长度从约 18.7 步降到 6.5 步，失败回合 return 从 -3.25 升到 -0.84，说明策略在学“尽早结束”，不是学会抓取。
   - 因此该 run 只能作为**阴性诊断 pilot**，不是 CIS 主结果，也不能支持方法有效性的结论。


2026-12-25 第二次诊断（暂停于 1,900 个有效 episode）：9 个 checkpoint 的确定性测试仍为 0/3,600，训练成功 0；actual sigma 稳定在 0.0788–0.0850，说明探索修复有效。但 return 与回合长度相关系数为 -0.953（19 步平均 return -3.44，14 步 -1.69），说明 `-0.05*t` 的时间惩罚仍让“更早失败”更划算。二次修复：`failure_penalty = -(3 + 0.25*(19-steps))`、时间惩罚改为常数 `-0.01/step`、`agent_mu` 零初始化；详见 `docs/CIS_evidence/mappo20_shared_seed0_20261225_paused_analysis.json`。


2026-12-25 第三次诊断（20:08 run，暂停于 597 个有效 episode）：训练稳定、全部 19 步、sigma 0.078–0.081 正常，但 return 恒定 +5.08（std 0.073）、min_distance 中位数 0.097、抓取传感器从未触发，两个 checkpoint 仍 0/800。原因是 (1) 超时未施加失败惩罚（done 未置 1），(2) proximity reward 对“停在目标附近不抓取”持续给正回报，(3) zero-init mean + sigma≈0.08 + entropy=0 使动作均值一直≈0。第二次修复：超时也算失败；failure penalty base 3→6，公式 `-(6+0.25*(19-steps))`；初始 sigma 0.15（上界仍0.15）；新增 initial_distance 日志。证据：`docs/CIS_evidence/mappo20_shared_seed0_20261225_200844_plateau_analysis.json`。

完整统计：`docs/CIS_evidence/mappo20_shared_seed0_20261224_analysis.json`；
镜像扭身诊断：`docs/CIS_evidence/mappo20_shared_seed0_pilot2_twist_summary.json`。
2026-12-25 已修正：20-D modes 的 entropy coefficient 设为 0；共享 20-agent 的 per-agent sigma 限制在 [0.02,0.15]；PPO.learn 现在记录实际 sigma/log_std 输出的均值、最小值和最大值；早停惩罚从 -2 改为 -6（晚停仍为 -3）。下一步先做 1,000–2,000 episode 诊断 pilot，通过后再重新跑正式 10k 多 seed 矩阵。实验计划见 `docs/CIS_实验计划_v4_20agent_20261223.md`。

## 测试与复现

```powershell
$env:PYTHONPATH = "D:\Webots2021a\Webots\lib\controller\python37;E:\humanoid-ladder-multimodal-fusion\code\core_project\project_Spatiotemporal_attention_mechanism"
$env:CUDA_VISIBLE_DEVICES = ""
python -X utf8 tests\test_cis_repairs.py
```

输出记录：`docs/CIS_evidence/test_cis_repairs_output.txt`。

## 引用与致谢

上游代码：<https://github.com/Annie-star317/Spatiotemporal_attention_mechanism>（commit
`714181ea5f688ace081bde888b143e61b12e0f35`）。相关先导工作与当前论文定位见
`docs/CIS_相关工作核查_20261223.md`。仓库 owner：`lms199909`。

2026-12-26：按 `docs/CIS_新创新点实验计划_20261226.md` 实现 C1 MCHSA、C2 PJE 及 B2/B3/B4 对照（`mchsa`, `mchsa_pje`, `pje_shared`, `pje_fixed`, `mchsa_no_role`, `hyper_id_shared`, `joint_independent`, `limb_shared`）；CPU单元测试全部通过，GPU pilot尚未运行。详细状态见 `experiments/configs/protocol_cis_innovation_20261226.json`。

2026-12-26：Webots GUI 启动由 `python_scripts/PPO/pilot_config.json` 选方法（当前 `pje_fixed`, seed0, 2000 episodes, 100 tests, checkpoint200）。在启动 Webots 前编辑该 JSON 即可切换 pilot 方法；显式 LADDER_* 环境变量仍优先。

2026-12-28：已启用不重启Webots的自动pilot队列：`pilot_sequence.json` 指定 `mchsa → hyper_id_shared → joint_independent → limb_shared → single_agent20 → pje_shared → mchsa_pje`；每组结束自动判定是否停止，状态写入 `docs/CIS_evidence/pilot_automation_status.json`。Webots快捷方式已默认 `--mode=fast`。首轮定时检查：21:25。

2026-12-29：第一自动队列已因 pje_shared 无信号停止（6/7 完成，mchsa_pje 未跑）；已配置探索匹配诊断新队列：`single_agent20`(σ上界0.15) → `joint_independent`(σ上界0.313) → `mchsa`(0.313) → `hyper_id_shared`(0.313)。状态文件重新初始化。

2026-12-29 17:54：作者决定所有训练不再使用2,000回合，统一为10,000 valid episodes（checkpoint200→50个、每个100tests）。`pilot_config.json` 与 `pilot_sequence.json` 已全部改为10,000并重置自动队列状态；之前所有2k结果仅为诊断pilot，不能作为最终结果。

2026-12-29 18:00：按作者指令，所有此前按2,000回合运行过的实验重设并重跑10,000回合（共11个方法/配置臂：single高/低、joint_independent高/低、mchsa高/低、hyper_id高/低、limb_shared、pje_shared、pje_fixed）。自动队列状态已重置为新group；预计总时长约60.7小时。
