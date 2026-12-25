# CIS_evidence — 复算与检索产出

本目录由 2026-12-22 对当前仓库的复算生成，**没有修改原始 `data/logs/`**。

| 文件 | 内容 |
|---|---|
| `checkpoint_metrics.csv` | 39 份 catch 日志逐 checkpoint 展开；有 `test_goal_*` 的点给实际 episode 编号、success_count k、test_count n；旧版无明细的点留空并标注 |
| `log_summary.csv` | 每份日志的 checkpoint 数、max、final、max checkpoint、max−final、逐次数组长度、seed 字段 |
| `selection_bias_top10.csv` | 主方法（两个版本）、RCCA、TCN、LinearTime、ECA、CBAM、GAM、Pyramid、Non-stationary 共 10 配置的 max 排名与 final 排名 |
| `evidence_summary.json` | 机器可读汇总：39 logs / 38×50 checkpoint / 36 带数组 / 1,800 点 round-trip 一致 / 无 seed 字段 / gap 中位 4.125pp |
| `audit_attention_shapes.py` + `audit_attention_shapes_output.txt` | 周知的时间注意力、退化交叉注意力、4 节点图的复现实验（CPU、无需 Webots） |
| `cis_papers_raw.json` | Crossref 检索得到的 278 条候选元数据（缓存，未筛选） |
| `CIS_related_papers_94.csv` | **最终清单 94 篇**，字段：category/year/title/first_author/authors/doi/article_url/pdf_url/doi_url |
| `CIS_related_papers_94.md` | 同样 94 篇按主题分组的可点击 Markdown 表 |

重要读法：
- `max_success_rate` 是旧稿口径的 best-of-50；`final_success_rate` 是最后一项 checkpoint，仅为描述统计，不是多种子均值。
- 39 份日志均无 seed；当前主方法 98.25 的 final 是 90.5，Ours run2 (2026-04-08) final 94.5。所有数字都不能当新版 CIS 主结果。
- 94 篇 CIS 论文由 Crossref 的 Complex & Intelligent Systems (ISSN 2199-4536) works 接口按主题 query 检索、按标题关键词/主题筛选；不是该刊全部论文。年份分布：2026:13、2025:30、2024:23、2023:14、2022:7、2021:7。PDF 链接样本已 HEAD 验证 200。

## 2026-12-22 References 重命名

- `References/` 下 94 个 DOI 命名 PDF 已全部改成对应 CIS 论文标题；映射表 `References_rename_map.csv`（old_filename → new_filename → DOI）。
- 4 个带 `_reference` 后缀的文件已按 DOI 去后缀一并重命名；冒号用全角 `：`，数学型标题规范为 `S²ES…`、`H²CAN…`。
- 技能 `cis-style` 的 `corpus_index.csv` 已同步新文件名；94/94 本地文件可定位。详见 `docs/References_重命名说明_20261222.md`。
