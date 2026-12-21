# Complete_Project · 人形机器人斜梯攀爬实验统一工程

把三套各自为政的代码（本文方法 / 单智能体 HPPO / 多智能体 PPO）收敛到一个工程里：
**一套配置、一套种子、一套结果格式、一套统计**，训练与评估代码保持原样。

> 整合原则：`vendor/` 里的厂商代码**不重写**，只做三件必要的改造（路径、种子、复位），
> 其余全部在外层用适配器包起来。这样即使某个方法内部要改，也不会牵连另外两个。

---

## 1. 为什么不是"直接合并文件夹"

三套代码放在一个进程里会立刻冲突：

| 冲突点 | 后果 |
|---|---|
| 都用 `python_scripts.Project_config` 这个模块名 | 后导入的覆盖先导入的 |
| 都写死绝对路径（`E:/project_MultiAgent_h`、`D:/Multi-Stage_Hybrid_Training`） | 互相覆盖 checkpoint 和日志 |
| 一个接受外部 `robot`，两个自己 `Environment()` | 入口签名不兼容 |
| 三个阶段命名不同（`catch/tai/upper` vs `grasp/lift`） | 结果没法进同一张表 |

所以本工程的做法是：**一次只加载一个 vendor，由适配器负责路径改写、参数适配、结果转换**。

---

## 2. 目录结构

```
Complete_Project/
├─ configs/                 # 换实验 = 换这里
│  ├─ base.json             #   公共默认值（阈值、回合数、统计参数）
│  ├─ exp_main_hhppo.json   #   本文方法：4 阶段
│  ├─ exp_single_hppo.json  #   基线 1：单智能体 HPPO
│  └─ exp_multi_ppo.json    #   基线 2：多智能体 PPO
├─ complete/                # 外层框架（本工程新增）
│  ├─ config.py             #   配置加载 / 深合并 / 校验 / 哈希
│  ├─ seeds.py              #   跨进程种子 + 复位位姿审计
│  ├─ stats.py              #   Wilson CI / McNemar / 跨种子聚合
│  ├─ schema.py             #   统一结果记录
│  ├─ results.py            #   结果落盘与读取
│  ├─ registry.py           #   实验注册表（换实验的唯一入口）
│  ├─ supervisor.py         #   复位与初始位姿随机化（三套共用）
│  ├─ selftest.py           #   不开 Webots 的自检
│  ├─ cli.py                #   python -m complete ...
│  └─ adapters/             #   三个方法的适配器
├─ controllers/
│  ├─ complete_controller/  #   Webots 机器人控制器（统一入口）
│  └─ new_ti_zi/            #   Webots Supervisor
├─ vendor/                  # 三套原始代码（尽量保持原样）
│  ├─ main_hhppo/
│  ├─ single_hppo/
│  └─ multi_ppo/
├─ worlds/                  # 唯一世界文件（控制器已改绑 complete_controller）
├─ tools/
│  ├─ aggregate.py          #   独立汇总脚本
│  └─ make_demo_results.py  #   造演示数据，验证统计链路
├─ tests/                   # 24 个单元测试（stdlib，无需 torch）
└─ results/                 # 运行产物（不入库）
```

---

## 3. 快速开始

**不需要设任何环境变量，也不需要控制台输入**——选实验 = 改 `complete/selection.py` 里的两行常量：

```python
SELECTED_EXPERIMENT = "main_hhppo"   # main_hhppo / single_hppo / multi_ppo
SELECTED_SEED = 0
```

改完保存，重新运行 Webots 的仿真即可。

```powershell
# 0) 自检：不启动 Webots，验证配置/种子/统计/结果四条链路
python -m complete selftest

# 0.5) 模型保存自检：确认 checkpoint 目录可写、torch 能存取（训练前必做）
python -m complete doctor
#   控制器在 train 模式启动时也会自动做这项检查，不通过直接中止（exit 4），
#   避免"跑了几十小时、一个模型都没存下来"。确需跳过：$env:COMPLETE_SKIP_SAVE_CHECK=1

# 1) 冒烟测试（2 个回合，几分钟）：改 selection.py 选 smoke 不行（它不是工作工程），
#    直接改 configs/smoke_test.json 里的 train.episodes，或先用 main_hhppo 跑正式实验
python -m complete use --experiment main_hhppo --seed 0   # 等价于手改 selection.py

# 2) 在 Webots 里打开 worlds/jiu_jia_zhua3.wbt，点运行
#    控制器会打印"配置来源 / experiment / seed / run_dir"，看到这些就说明通了

# 3) 换工程/种子：改代码，或用命令帮你改
python -m complete use --experiment single_hppo --seed 1

# 4) 看有哪些实验 + 当前选择
python -m complete list

# 5) 需要多跑几个种子时，生成启动脚本（每个种子一份 launch.ps1）
python -m complete run --config configs/exp_main_hhppo.json

# 6) 跑完汇总
python -m complete stats
```

`stats` 输出示例（用 `tools/make_demo_results.py` 的演示数据）：

| 方法 | 阶段 | 运行数 | 回合数 | 成功率(均值±std) | 95% Wilson CI |
|---|---|---|---|---|---|
| main_hhppo | catch | 3 | 300 | 70.0% ± 4.0% | [64.6, 74.9]% |
| multi_ppo | tai | 3 | 300 | 0.3% ± 0.6% | [0.1, 1.9]% |

---

## 4. 换实验的三种方式

**方式 A：换配置**（最常用）

```powershell
python -m complete plan --config configs/exp_single_hppo.json
python -m complete plan --config configs/exp_main_hhppo.json --mode train --seeds 3 4 5 --episodes 50
```

**方式 B：加一个新实验** —— 写一份 `configs/exp_xxx.json`，在 `complete/registry.py` 里加一条：

```python
"my_exp": {
    "method": "main_hhppo",          # 结果里记的方法名
    "vendor": "main_hhppo",          # vendor/ 下用哪套代码
    "stages": ["catch", "tai"],      # 只跑这两个阶段
    "adapter": "complete.adapters.main_hhppo:MainHHPPOAdapter",
},
```

**方式 C：命令行覆盖**（调试用）

```powershell
python -m complete plan --config configs/exp_main_hhppo.json --stages catch tai --episodes 20
```

> 配置里的 `stages` 决定跑哪几个阶段；`train.stages` 决定训练哪几个。
> 两者分开，是因为"只训抓取、但要评估全部阶段"是常见需求。

---

## 5. 随机种子：为什么必须跨两个进程

Webots 这套工程有两个独立进程：

1. `complete_controller`（控制器）：跑策略、做更新；
2. `new_ti_zi`（Supervisor）：`simulationResetPhysics()` + 初始位姿随机化。

**只给控制器设种子是没用的**——Supervisor 的 `numpy.random` 还是自由的，
每次复位的机器人位置都不一样，于是"同种子"根本不成立。原工程就是这个状态。

本工程的处理：

```
控制器 write_seed_file(run_dir/seed.txt)
        ↓
Supervisor 启动时 read_seed_file → np.random.seed(seed)
        ↓
每次复位 → 追加一行 poses.jsonl
```

`poses.jsonl` 让"复位到底有没有随机化"变成可查的事实。用 `complete.seeds.pose_statistics()`
可以看到 x/y/z 的实测范围；如果 x 的跨度远小于配置的 ±0.075，说明复位没生效。

**可复现的边界**（论文里要如实写）：

* 能做到：相同配置 + 相同种子 → 相同的位姿随机序列、相同的网络初始化；
* 做不到：逐帧 bit 级一致。Webots 物理引擎与多进程时序没有严格确定性保证。
* 因此正确表述是「固定种子下的可重复实验」，不是「完全复现原图」。

---

## 6. 统计：为什么不是直接报 k/n

100 回合成功 63 次就写 63%，是不严谨的：换 100 回合可能是 52% 或 73%。
`complete/stats.py` 提供三件事：

| 函数 | 用途 |
|---|---|
| `wilson_ci(k, n)` | 二项比例的 Wilson 区间（n 小、比例靠近 0/1 时比正态近似稳） |
| `aggregate(records)` | 按 (方法, 阶段) 聚合：跨种子均值±std + 合并样本的 Wilson 区间 |
| `mcnemar_exact(b, c)` | 两个方法在**同一批回合**上的配对检验 |
| `summarise_full_climb(cycles)` | 整链测试：成功率、最高/平均阶数、折算高度、失败阶段分布 |

McNemar 只有在"两个方法跑同一批回合"时才有意义——这正是统一评估协议的价值。

---

## 7. 结果目录与格式

```
results/<experiment>/<mode>/seed<k>/
├─ results.jsonl     # 统一格式，一行一条（追加写，中断不丢）
├─ summary.json      # 该种子按阶段汇总
├─ run_meta.json     # 配置快照 + 种子 + 配置哈希（数据可追溯）
├─ seed.txt          # 给 Supervisor 读的种子
├─ poses.jsonl       # 每次复位的位姿（复位审计）
├─ ckpt/             # 各阶段 checkpoint
├─ logs/             # 厂商原始日志（原样保留）
└─ launch.ps1        # 启动脚本
```

统一记录格式：

```json
{
  "method": "main_hhppo", "stage": "catch", "seed": 0,
  "episodes": 100, "successes": 70, "success_rate": 0.7,
  "config_hash": "50ede60fc02a61e5", "model_path": "catch_hppo_5000.ckpt",
  "duration_s": null, "timestamp": "2026-11-30T17:20:00",
  "extra": {"source_file": "...", "assumed_episodes": false}
}
```

`assumed_episodes=true` 表示厂商文件里没写每点回合数，按配置的 `episodes_per_stage` 反推的——
出表前要把这类记录挑出来核对，别把假设当事实。

---

## 8. 已知问题（整合不会自动修复，必须知道）

| # | 问题 | 影响 | 处理 |
|---|---|---|---|
| 1 | `decision` / `catch` / `tai` **没有 checkpoint**（只有 upper 有 7 个） | 无法直接复评，必须重训 | 见 `README` 第 9 节 |
| 2 | upper 阶段**两份结果冲突**：同一批 ckpt 一份 0.96、一份 0.36 | 结论级差异 | 用统一脚本重评（7 个 ckpt，约 2 h） |
| 3 | 多智能体 PPO 踩踏阶段历史成功率 **0.24%**（`learn()` 大量回合未触发） | 该基线等于没训 | 先修 `learn()` 触发条件再重训 |
| 4 | 单智能体基线依赖 `torch_geometric` + PyTorch 1.13/cu117 | 40 系显卡可能跑不起来 | 用 CPU 或升级 torch（需改旧 API） |
| 5 | 单智能体/多智能体**没有逐阶段批测脚本** | `evaluate` 会跳过这些阶段（`plan` 里可见） | 后续接主工程评估器 |
| 6 | 厂商代码里仍有 YOLO 残留（`models/`、`utils/segment` 已剔除） | 一般不影响 PPO | 不动 |
| 7 | `vendor/*/controllers/Train_main` 仍写死旧路径 | 误启动会失败 | 请统一用 `complete_controller` |
| 8 | 训练曲线绘图脚本未整合 | 4 阶段 reward/loss 图仍需手画 | TODO：从 `logs/*.json` 统一出图 |

---

## 9. 与论文表 4 的对应

| 表 4 的一行 | 用哪个实验 | 现有数据 |
|---|---|---|
| 本文方法 | `exp_main_hhppo` (mode=test) | decision/catch/tai 有 JSON；upper 需重评；full_climb 缺失 |
| 单智能体 HPPO | `exp_single_hppo` | 163 模型 × 100 回合的 `batch_summary.csv`（含 e2e），可先导入 |
| 多智能体 PPO | `exp_multi_ppo` | 只有训练日志；踩踏未收敛，需重训 |

要把已有的旧数据接进来，写一个一次性导入脚本把 CSV/JSON 转成 `Result` 追加进
`results/<exp>/<mode>/seed<k>/results.jsonl` 即可，`stats` 不关心数据来自哪次运行。

---

## 10. 相对原工程改了什么（全部可回溯）

| 文件 | 改动 | 原因 |
|---|---|---|
| `vendor/*/controllers/new_ti_zi/new_ti_zi.py` | 换成 4 行 shim，指向 `complete/supervisor.py` | 统一复位逻辑 + 跨进程种子 + 位姿审计 |
| `vendor/main_hhppo/python_scripts/PPO/utils/Webots_interfaces.py:470` | `robot_pos.txt` 路径改读 `COMPLETE_ROBOT_POS` / `COMPLETE_RUN_DIR` | 原为写死 `D:\...`，换机即失效 |
| `vendor/main_hhppo/python_scripts/PPO/test/tai_test.py:424` | 同上 | 同上 |
| `worlds/jiu_jia_zhua3.wbt` | `controller "Train_main"` → `controller "complete_controller"` | 统一入口 |

> **为什么只有一个世界文件**：三套 vendor 各自带了一份 `.wbt`，但实测两份主文件的
> SHA256 完全相同，与单智能体那份的差异只有「视角位姿、机器人保存时的残余速度、
> 关节位置末位小数」——节点数完全一致（101 DEF / 44 Solid / 58 Shape / 21 TouchSensor），
> 横档几何也一致（10 根，45°，间距 0.07 m）。这些差异在运行时会被 Supervisor 的复位覆盖，
> 因此三套方法共用同一个世界；原始版本仍保留在各自的 `vendor/*/worlds/` 里备查。
| `vendor/*/python_scripts/Project_config.py` | **未改动**，由适配器运行时覆盖 `path_list` | 少改厂商代码，降低回归风险 |

> `path_list` 的覆盖发生在 `Adapter.patch_paths()`：按 key 名（`resetflag` / `model_path` / `log` / `photo`）
> 把绝对路径映射到本次 run 目录，因此三套方法可以并存、互不覆盖。

---

## 11. 环境要求

* Webots **R2021a**（Python 绑定 ≤3.9；`libraries/python37|38|39` 里的 `.pyd` 只支持到 3.9）
* Python 3.7–3.9（跑 Webots 控制器）；本工程的 `complete/` 包自身兼容 3.7+
* NumPy、Pillow；训练另需 PyTorch
* 单智能体基线额外需要 `torch_geometric`（+ `torch-scatter` / `torch-sparse` / `torch-cluster`）

```powershell
pip install -r requirements.txt
```

---

## 12. 待办（建议按此顺序）

1. **重评 upper 的 7 个 ckpt**，定掉 0.96 / 0.36 之争（2 h，收益最高）
2. 把 `batch_summary.csv` 与已有 `*_success_rates.json` 导入 `results/`，出一版完整主表
3. 重训 `decision` / `catch` / `tai`（2–3 天）→ 才有 ckpt 跑完整爬梯
4. `full_climb` 100 轮（4–8 h）
5. 修多智能体踩踏的 `learn()` 触发条件，重训（9 h）
6. 3 个种子（1–2 周机时）
7. 统一绘图脚本（4 阶段 reward/loss + 门控开启率 `gate_*_ratio`）

---

## 13. 选择实验：改代码

打开 **`complete/selection.py`**，改这两行：

```python
SELECTED_EXPERIMENT = "main_hhppo"   # main_hhppo / single_hppo / multi_ppo
SELECTED_SEED = 0
```

保存后重新运行仿真（Reload World 或重新 Play）即可生效。

顺便可以在这里覆盖配置字段，免得去改 json：

```python
OVERRIDES = {"train": {"episodes": 50}}
```

也可以让命令帮你改这两行（效果完全相同）：

```powershell
python -m complete use --experiment single_hppo --seed 1
python -m complete use --config configs/exp_main_hhppo.json --seed 0   # 用配置文件名反推
python -m complete list                                               # 看当前选择
```

### 为什么不再用控制台菜单

之前试过 `print + input` 读编号，但 Webots 给控制器的 stdin 是"已连接但没有数据的管道"：
`input()` 既不返回也不抛错，**永久阻塞**；控制器一阻塞就不再 `step()`，Webots 主循环跟着卡住，
控制台输出也被压到进程被强杀时才刷出来，最后报

```
WARNING: complete_controller: Forced termination (because process didn't terminate itself after 1 second).
```

所以菜单模块（`complete/menu.py`、`configs/active.json`、`configs/menu.json`）已经**全部删除**，
选择改由 `complete/selection.py` 这个纯代码常量承担——没有输入、没有等待、不会阻塞。

> 优先级：`COMPLETE_CONFIG` 环境变量 > `selection.py` > （启动脚本场景）。
> `launch.ps1` 里用的就是环境变量，所以多跑种子时它会覆盖 `selection.py` 的选择，二者不冲突。

> ⚠️ **Webots 会回写世界文件**：只要世界在 Webots 里打开着，运行/退出时它就会用内存中的版本
> 覆盖磁盘文件。所以改 `.wbt` 之前请先关闭世界（不保存），或在 GUI 里改完再保存。

---

## 14. 分阶段链式训练（推荐用于踩踏 / 上层抓取）

四阶段耦合训练的问题：计数器不同步，上层抓取只在 4.2% 的决策里被触发，
等它攒到 10000 回合约需 **8 天**，而 96% 的算力都花在"等"上。

`train.mode = "chain"` 改成**只训一个阶段，前置阶段用冻结模型跑**：

```
tai   训练：每回合 = 冻结的抓取跑一遍 → 训练踩踏
upper 训练：每回合 = 冻结的抓取 + 冻结的踩踏 → 训练上层抓取
```

它保留**真实的前置状态分布**（不像"直接把机器人摆到台阶上"那样引入偏移），
但省掉决策循环与无关阶段：上层抓取从 **67 s/回合** 降到约 **16–20 s/回合**。

```powershell
python -m complete use --experiment chain_upper --mode train --seed 0
# 或在 selection.py 里：SELECTED_EXPERIMENT = "chain_upper"
```

可用配置：`configs/exp_chain_upper.json`、`configs/exp_chain_tai.json`。

**三个关键设计**：

| 设计 | 做法 |
|---|---|
| 模型保存 | 由 `complete/checkpoint_io.py` 自己存（每 `save_every` 回合），**不经过厂商的 `safe_save_checkpoint`**，失败会抛异常而不是静默 |
| 模型清单 | 每次保存写进 `results/<exp>/models.json`：阶段 / 回合 / 种子 / 文件 / 验证成功率 |
| 选模 | `tools/select_best.py` 按成功率（同分取回合数多者）取 top-k，供下一阶段加载 |

```powershell
# 从批测结果里挑 top-3（也支持指向历史数据目录）
python tools/select_best.py --exp main_hhppo --all-stages --top 3 --write
python tools/select_best.py --exp-root "D:\旧数据\模型测试" --stage catch
```

> ⚠️ **不要用测试集选模**。`select_best` 会优先读文件名带 `val` 的批测结果；
> 若只有测试集结果，报出去的阶段成功率会偏乐观（best-of-N 偏差）。

**与耦合模式的对照**：

| | 耦合（`mode=full`） | 分阶段（`mode=chain`） |
|---|---|---|
| upper 每回合 | ≈ 67 s | ≈ 16–20 s |
| upper 10000 回合 | ≈ 8 天 | ≈ 2 天（配合 `--mode=fast` 与压缩整定可到 14–17 h） |
| 状态分布 | 真实整链 | 真实前置（冻结模型） |
| 风险 | 计数器互相拖累 | 前置冻结后，若前置再更新需重训下游 |

---

## 15. 常见问题

### 抓取成功一次之后，程序就退出了

**这不是崩溃，是训练预算用完了。**

冒烟测试配置 `configs/smoke_test.json` 里 `train.episodes = 2`，而
`PPO_episoid_0` 在"只训抓取"模式下是：

```python
while catch_episode <= episodes_to_finish:   # 2
    _, catch_episode = PPO_catch_episoid(...)
print("地面上抓取训练结束")
return                                        # → 控制器 main 返回 → 进程退出
```

控制器进程一退出，Webots 里的机器人就不再受控，看起来像"程序停了"。

三个处理方式：

1. **继续训练**：换正式配置 —— `python -m complete use --config configs/exp_main_hhppo.json`（10000 回合）；
   或把 `smoke_test.json` 的 `train.episodes` 改大（如 50）再跑。
2. **跑完停在仿真里观察**：`smoke_test.json` 已经设了 `"hold_after_finish": true`，
   训练结束后控制器会保持在线继续 `step`，机器人待在原地不动。
   正式实验若也想这样，在配置里加 `"hold_after_finish": true`。
3. **确认是否真的崩**：真崩会有 `Traceback`。只有一行"本次运行结束（训练/评估预算已用完）"就是正常收尾。

### 训练跑了很久，checkpoints 目录还是空的

**已知根因：工程路径含中文。** `torch.save(obj, "E:\...\机器人\...\a.ckpt")` 会抛

```
RuntimeError: Parent directory E:\...\model_path_catch_PPO_h does not exist.
```

但目录其实是存在的——因为 `torch.save` 底层的 `PyTorchFileWriter` 用**窄字符（ANSI/GBK）路径**
打开文件，中文被曲解；而 Python 自己的 `open()` 处理 Unicode 没问题（所以日志都能写）。

**修复**：先 `torch.save` 到 `BytesIO`，再用 `write_bytes` 落盘。已改的位置：

| 位置 | 说明 |
|---|---|
| `complete/torch_io.py` | 新增：`save()` / `load()` / `native_save_works()` |
| `complete/checkpoint_io.py` | 链式训练的模型保存走 `torch_io.save` |
| `complete/checkpoint_guard.py` | 自检同时探测"原生路径"与"内存中转"，后者可用即判通过 |
| `vendor/main_hhppo/.../utils.py` | `safe_save_checkpoint` 改为内存中转 |
| `vendor/single_hppo/.../PPO_episoid_1.py` | 两处 `torch.save` 改为 `_save_ckpt` |
| `vendor/multi_ppo/.../PPO_episoid_1.py`、`PPO_episoid_2_1.py` | 同上 |

现在自检会显示：

```
[checkpoint]  model_path_catch_PPO_h   写入=ok  torch=ok  → ok
```

（若原生路径不可用，说明里会写"原生 torch.save 不可用：...；已改用内存中转"。）

> 更彻底的替代方案：把整个工程放到**纯英文路径**（如 `E:\ladder\`），
> 连 `torch.load` 之外的第三方库也不会再碰到同类问题。但当前修复已经够用。

**排查命令**：

```powershell
python -m complete doctor
```

它会检查四个子目录的：① 是否存在 ② 是否可写 ③ 磁盘剩余空间 ④ **torch.save/load 往返**，
结果同时写到控制台和 `logs/checkpoint_selfcheck.json`。

控制器在 `mode=train` 启动时也会自动执行这项检查；**不通过会直接中止（exit 4）**，
不会让你白跑。厂商的 `safe_save_checkpoint` 也已改成打印完整异常栈 + 成功日志，
控制台里能看到每个存盘点的结果。

### 运行中什么都不打印，结束后一次性批量打印，还报 Forced termination

**根因：控制器卡在 `input()`。** Webots 的 stdin 是"已连接但没有数据"的管道，
`input()` 永久阻塞 → 控制器不再 `step()` → Webots 主循环等待 → 控制台消息被压住；
你结束任务时进程被强杀（1 秒超时），缓冲区内容才一次性出现。

**修复：菜单与输入全部删除。** 现在选实验改 `complete/selection.py` 的常量，
控制器里没有任何 `input()`，启动即开始训练。

如果还看到这条警告，说明加载的是旧代码——确认 `complete/` 下**没有** `menu.py`。

### 为什么没有"选择实验"的菜单了

因为 Webots 里没有可用的交互输入通道：控制器的 stdin 不是终端，`input()` 会永久阻塞并冻结仿真；
键盘设备方案又会在场景树里多一个节点、还要 3D 视图有焦点。所以选择改成**代码常量**
（`complete/selection.py`），确定、可版本管理、不会阻塞。

### 控制台出现 `Warning: "keyboard" device not found`

**不会再出现了。** 该警告来自早期版本探测键盘设备；键盘方案与世界文件里的 `Keyboard` 节点都已移除。
如果还看到，说明 Webots 加载的是旧世界文件，File → Reload World 即可。

### `[complete_controller] 缺少环境变量 COMPLETE_CONFIG`

**已修复。** 早期版本要求手动设环境变量，但 Webots 是独立 GUI 程序，
它的环境变量只继承自"启动它的进程"——双击图标或用编辑器里的 Run 按钮时根本传不进去。

现在配置解析顺序（见 `complete/runtime.py`）是：

1. `COMPLETE_CONFIG` 环境变量（`launch.ps1` 会用，优先级最高）；
2. **`complete/selection.py` 的 `SELECTED_EXPERIMENT`**（日常走这条）；
3. 都没有才报错，并提示去改 `selection.py`。

所以正常流程只需要：改 `selection.py`（或 `python -m complete use --experiment ...`）→ 在 Webots 里点运行。

### 控制器起来了，但报 `找不到 robotis_op2 节点`

世界文件里的机器人 DEF 名被改过。检查 `worlds/jiu_jia_zhua3.wbt` 里是否有 `DEF robotis_op2`，
或改 `complete/supervisor.py` 里的 `getFromDef("robotis_op2")`。

### 卡在 "等待 resetFlag=0"

两个进程没握上手：
1. 确认 `results/<exp>/<mode>/seed<k>/state/resetFlag.txt` 存在；
2. 确认 Supervisor 也起来了（世界里有 `new_ti_zi` 这个控制器）；
3. 若 run 目录不一致，看两边日志里打印的 `run_dir` 是否是同一个。

### `ModuleNotFoundError: torch_geometric`

只有单智能体基线需要它。按 `安装流程.md` 装与 torch 版本匹配的轮子；或先只跑主方法
（`configs/exp_main_hhppo.json` 不需要 PyG）。

### 训练跑太久，想先试小规模

把配置里的 `train.episodes` 改小（已通过 `COMPLETE_MAX_EPISODES` 传给厂商代码），
或直接用 `configs/smoke_test.json`（2 个回合）。
