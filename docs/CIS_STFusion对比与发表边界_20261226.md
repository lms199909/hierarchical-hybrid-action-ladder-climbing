# CIS 方案：与同实验室 STFusion-Net 的架构对比与发表边界（2026-12-26）

> 不覆盖 `docs/CIS_创新点重构_20261226.md`。本文件只回答：当前时空注意力架构与同实验室另一组 STFusion-Net 是否相同、差异是否足以支持发表。

## 1. STFusion-Net 的公开信息

- Xue Gao, Guodong Zhao, Mingshuo Liu, *STFusion-Net: An Attention-based Spatio-Temporal Feature Fusion Deep Reinforcement Learning for Humanoid Robots Ladder Grasping*, IEEE SMC 2026, pp. 3769--3774. DOI: 10.1109/SMC63593.2026.11789164.
- 根据公开摘要、OpenAlex 摘要和 IEEE 页面片段：
  - 任务是 humanoid inclined ladder grasping，Webots，静态/动态场景；
  - **Squeeze-and-Excitation CNN (SE-CNN)** 提取视觉空间特征；
  - 对 **IMU 数据的时序依赖**建模；
  - 用 **cross-modal multi-head self-attention** 自适应加权、交互融合空间视觉特征、动态时间特征和机器人关节角；
  - 强化学习算法是 **Dueling DQN**；
  - 与 vision-only、joint-only、简单拼接基线比较，报告静态 99%、动态 90%。
- 以上来自公开摘要；论文全文的精确层数、输入切片、动作空间、seed 数等需要读全文后才能确认。

## 2. 当前架构的不同点（可以确定）

| 维度 | STFusion-Net（公开摘要） | 当前工作 |
|---|---|---|
| 研究主题 | 人形斜梯抓取，时空注意力融合 | 同一任务/同一主题线 |
| 空间视觉编码 | SE-CNN，强调通道重标定 | CBAM；同时输出全局向量 + 16 个 spatial tokens |
| 时序来源 | 对 IMU 时序建模 | 无 IMU 输入；对历史图像全局向量和 20 维关节角历史做因果时序建模，窗口 20 |
| 时序结构 | 摘要未给出细节 | 因果 self-attention + 因果 cross-modal attention；PPO 更新时重放因果历史前缀 |
| 关节表示 | 融合时使用关节角特征 | 20 节点运动学图（15 父子边 + torso clique，共25边）→ SAGE/GAT → 每个关节一个空间 token |
| 跨模态融合 | cross-modal multi-head self-attention 融合空间/时间/关节角 | 16 图像 tokens ↔ 20 关节 tokens 的 token 级双向 cross-attention，再生成 per-joint spatial token |
| 策略/价值参数化 | Dueling DQN（公开摘要没有说多智能体/参数共享） | 20 个关节 agents 共享 encoder 与 actor head；每个 agent 有自己的 token 条件分布 + 中心化 critic |
| 学习算法 | Dueling DQN（value-based/off-policy 家族） | MAPPO-style PPO（on-policy、连续动作 tanh-Gaussian、clip surrogate、GAE、episode history replay） |
| 动作接口 | 公开摘要未说明为 20 维连续动作 | 20 维有界残差关节动作；镜像符号规范化、关节限位裁剪 |
| 统计口径 | 报告静态/动态成功率 | 当前 CIS 版使用固定末端 checkpoint、3 seeds×400、all-attempt/invalid/early-fail 统计（尚无正结果） |

**结论：不是同一个架构。** 相同的是任务与应用场景、跨模态时空注意力的高层叙事；不同的是视觉编码器、时序输入与结构、是否显式建运动学图、单智能体/多智能体设置、参数共享方式、RL 算法与动作接口。

## 3. 但“架构不同”不等于“足够发表”

参考 CIS 的要求：CIS 是 Q2 的应用面较广的期刊，重视清楚问题、方法贡献、公平实验和可复现性（工作区 94 篇 CIS 语料中 RL/机器人、MARL、多模态/注意力、图/时空都是常见主题）。但公开的 [CIS Submission guidelines](https://link.springer.com/journal/40747/submission-guidelines) 明确要求：投稿时工作不能已在别处发表，也不能同时在他处审稿。会议论文的“substantial extended version”是否可以再投期刊，需要编辑确认；不能默认可以。不同架构并不能自动消除“先前会议论文”的自重复/重合风险。

**必须做/不能做：**

1. **必须引用 STFusion-Net**，并在 Related Work 和 Introduction 明确它在同一任务、同一组/作者线上的先导地位；不能隐瞒。
2. **必须披露作者/课题组关系**；在 Cover Letter 中说明这是对先前会议工作的扩展（如编辑允许）；核对两文的正文、图、表、代码/数据是否有大量复用，避免 text/figure/data overlap。
3. **不能把“时空注意力用于斜梯抓取”作为新贡献**；我们的新增贡献必须落在：20-agent 共享参数 MAPPO、关节级运动学图 token、因果历史 replay、以及新的 morphology-conditioned shared actor / progressive joint-agent expansion（前一版方案 C1/C2）等 **STFusion-Net 没有的机制**上。
4. **需要与 STFusion-Net 做对比/定位**：至少给同任务且相近协议下的比较；如果其代码/数据不可得，必须明确说明不可直接比较的原因、避免把 99%/90% 与我们的 0/20,000 混为同协议结果。
5. **不能只做 DQN→PPO 的换算法**：这通常只会被视为 incremental extension；需要提出并验证新的机制（例如 C1/C2），或给出足够强的多seed、多对照实证。

## 4. 当前是否能发表

- **按当前实验证据：不能。** 最新完整 10,000-episode seed-0 run 的最终确定性测试是 **0/20,000**，训练中约 32/10,000 次随机成功；没有正结果，无法证明任何架构优势。
- **如果只是对 STFusion-Net 换架构**：即使做出正结果，若主要卖点仍是“attention fusion”，CIS 审稿风险高，且可能被认定为不充分的扩展。
- **如果按前一版方案 C1/C2 做出实质新机制，并满足编辑允许扩展、透明引用、三种子正结果、强基线、完整消融**：才有可能达到 CIS 的贡献门槛；仍然不是保证录用。
- **期刊政策上**：建议在正式投稿前给 CIS 编辑发 pre-submission inquiry，附上 STFusion-Net 引用信息和一页差异说明；若编辑不允许，则改投允许会议扩展的 venue，或把工作定位为全新 preprints/journal version 前先清理重复内容。

## 5. 一句话回答

当前时空注意力架构**与同实验室 STFusion-Net 不相同**（视觉编码器、时序来源、图 token 结构、算法、动作空间和多智能体设置均不同），但**“时空注意力用于斜梯抓取”这一高层主题相同**。因此：不能以“架构不同”为由声称自动可发；只有补充明确的新机制（C1/C2）和正实验、主动披露并取得编辑对扩展稿的许可，才有发表可能；当前 0/20,000 的测试结果意味着按现状不具备发表条件。
