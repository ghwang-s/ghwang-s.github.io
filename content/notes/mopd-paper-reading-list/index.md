---
title: '多师在策略蒸馏（MOPD）论文与技术报告专题索引'
summary: '按研究主题系统整理 2026 年多师在策略蒸馏（MOPD）相关的代表性工业界技术报告与学术论文，涵盖范式与旗舰实践、损失平均与梯度竞争、优化动力学与数值精度、多教师路由、长程 Agent 视野课程，以及行为脱节与泛化边界。'
date: 2026-12-04
authors:
  - me
tags:
  - MOPD
  - OPD
  - Knowledge Distillation
  - Reinforcement Learning
  - Post-Training
  - Reading List
math: true
toc: true
---

多师在策略蒸馏（Multi-Teacher On-Policy Distillation, MOPD）已成为大模型后训练阶段将多个垂直领域 RL 专家整合进单一通用底座的主流路线。本文按研究主题整理近年来读过的一批代表性工业界技术报告与学术论文，文末汇总了跨论文的综合 Takeaway 与对应实证（仅供参考）；关于长度偏置、标量梯度竞争与工程实践细节的展开推导，可分别参阅本站笔记 [长度偏置分析](/notes/opd-grpo-length-bias/)、[MOPD 梯度竞争分析](/notes/mopd-gradient-competition/) 与 [OPD 工程实践六类问题](/notes/opd-practical-challenges/)。

---

## 一、MOPD 范式奠基与一线工业界实践

这一脉络确立了“分域并行 RL 训专家 $\rightarrow$ MOPD 统一合版”的后训练框架，并给出了千亿至数万亿参数 MoE 模型上的完整工程实证。

- **MOPD（范式代表）** — *MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training*（Ma et al., 2026.06，[arXiv:2606.30406](https://arxiv.org/abs/2606.30406)）  
  系统提出并形式化 MOPD 范式，对比 Off-Policy SFT 与大杂烩 Mix-RL 在多能力整合上的退化与低效，讨论单采样 token 与 Top-$k$ 词表监督的权衡。

- **MiniMax-M4** — *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*（MiniMax, 2026.12，[GitHub Technical Report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)）  
  2.74T 总参 / 66B 激活原生多模态 MoE，采用“Scale-Out（28 领域 RL 专家）$\rightarrow$ Scale-In（MOPD）”策略（RL 总算力占预训练 21%）。关键做法与发现：
  - 目标函数采用纯单采样 token 对数概率差 + 非对称优势裁剪（无归一化/centering）+ 单边上界截断 CISPO，不混入 outcome reward；
  - 发现默认 Muon 动量 $\beta = 0.95$ 在异步 MOPD 中会引发早期剧烈掉点与更差的稳态平台，降至 $\beta = 0.80$ 显著改善收敛；
  - 引入 **Staged Horizon Expansion**（前缀截断 $\rightarrow$ 按域按需扩窗），在 40% 算力内追平或略超单域专家；
  - 系统侧（Forge）通过独立 Expert Nodes + 压缩权重差量（1%–10% 体积，<10s 切换）+ 半异步长尾快车道支撑 40+ 专家高效合版，并从 1M 中训练起贯通 FP4/FP8 QAT 压低训推不一致。

- **Kimi K3** — *Kimi K3: Open Frontier Intelligence*（Kimi Team, 2026.07，[arXiv:2607.24653](https://arxiv.org/abs/2607.24653)）  
  2.8T Stable LatentMoE，先训练 `3 域 × 3 档推理强度 (low/high/max)` 共 9 个专家再做条件 MOPD（§4.1.3）。报告实证在 2.8T 规模下，Top-$k$ 蒸馏相比 1-标量裁剪 reverse-KL OPD 并无收敛或精度优势；并在全后训练阶段引入 MXFP4 QAT 统一训推量化路径。

- **DeepSeek-V4** — *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*（DeepSeek-AI, 2026.06，[arXiv:2606.19348](https://arxiv.org/abs/2606.19348)）  
  放弃多域混合 RL 路线，先独立培育多垂直领域专家，再通过 MOPD 将各专家能力整合至统一基座。

- **MiMo-V2-Flash** — *MiMo-V2-Flash Technical Report*（Xiaomi LLM-Core, 2026.01，[arXiv:2601.02780](https://arxiv.org/abs/2601.02780)）  
  较早在大规模稀疏 MoE 上验证多专家 MOPD 合版并分析 Top-$k$ 词表监督实践效果的工业技术报告。

- **Nemotron 3 Ultra** — *Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning*（NVIDIA, 2026.06，[arXiv:2606.15007](https://arxiv.org/abs/2606.15007)）  
  在初步 MOPD 实验中报告更宽词表监督并未带来优于单采样 token 的性能优势（§3.3.5）。

- **AReaL（开源参考实现）** — *Multi-Teacher On-Policy Distillation in AReaL*（Tsinghua IIIS & Ant Group，[GitHub Docs](https://github.com/areal-project/AReaL/blob/main/docs/en/algorithms/mopd.md)）  
  开源实现了支持多教师加权组（加权 Reverse-KL + 单边重要性比率上限 `importance_ratio_cap`）及可选联合 RL 损失的 MOPD 流程；当前开源版采用 Rollout / Teacher / Train 三阶段互斥混部以适配多大模型教师显存约束。

---

## 二、损失平均、梯度竞争与动态预算调度

针对多域合版中的序列长度悬殊、反馈刻度差异与收敛速度异步问题，这一组工作从标量加权和预算分配层面给出诊断与修正（详见 [MOPD 梯度竞争分析](/notes/mopd-gradient-competition/)）。

- **Open-MOPD** — *Open-MOPD: Diagnosing and Fixing Capability Imbalance in Multi-Teacher On-Policy Distillation*（Gao et al., 2026.08，[arXiv:2608.19098](https://arxiv.org/abs/2608.19098)）  
  指出标准全局 `token-mean` 下跨领域长度差（如 Math/Code 约 10.5K vs. IF 约 409 token）使短域仅获约 1% 梯度 token 而严重停滞；提出 **Token-Share Balancing**（等价于域内 `token-mean`）、**Gap-Aware Dynamic Budget Allocation** 与 **Student Reward Refresh**。

- **DN-MOPD** — *Beyond Teacher Assignment: Domain-Normalized Multi-Teacher On-Policy Distillation*（Li et al., 2026.09，[arXiv:2609.35347](https://arxiv.org/abs/2609.35347)）  
  剖析回复级平均（DR）叠加不同领域专家 `log-ratio` 分布刻度差（$\sigma_d$ 实测相差约 5.9×）引发的梯度垄断；其附录 D.5 进一步揭示，**在回复等权下，极短回复样本的高方差噪声会急剧放大梯度范数**（如 IF 领域半批梯度余弦由初始 0.41 跌至第 80 步的 -0.07，少数极短回复撑起巨型梯度范数并占据 94% 原始梯度份额）。提出按领域反馈标准差对优势缩放。

- **$D^3$-MOPD** — *D³-MOPD: Dynamic Domain ScheDuling for Efficient Multi-Teacher Distillation*（Sun et al., 2026.08，[arXiv:2608.24987](https://arxiv.org/abs/2608.24987)）  
  针对不同领域收敛速度差异，利用各域 Reverse-KL 残差轨迹在线动态调度采样比例，将后期算力从已饱和领域转移至仍在爬坡的高难度领域。

- **UC-MOPD** — *Recovering General Capabilities via Uncertainty-Calibrated Multi-Teacher On-Policy Distillation*（Liu et al., 2026.08，[arXiv:2608.26735](https://arxiv.org/abs/2608.26735)）  
  研究垂类特化与通用能力保持之间的权衡，指出常规在线采样难以暴露高正优势 token 且单凭优势符号无法判定更新方向可靠性，提出基于不确定性校准的样本与更新筛选策略。

---

## 三、优化动力学、词表监督与数值精度机理

这一脉络超越高层指标曲线，直接在梯度、优化器状态和浮点精度层面剖析 MOPD / OPD 的内部工作机理。

- **From Gradients to Capabilities** — *From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation*（Zhu et al., 2026.10，[arXiv:2610.02179](https://arxiv.org/abs/2610.02179)）  
  在 Qwen3-1.7B（4 域 RL 教师）与 SmolLM3-3B 上开展控制变量机制诊断，得出四项关键发现：
  1. **平均规则的协方差恒等式**：DT 虽固定各域总权重，但域内仍按 $\mathrm{Cov}_d(T, g)/\bar{T}_d$ 向长回复偏移；没有任何平均规则在所有任务上占优，且 4K $\rightarrow$ 8K 拉长上限的收益强依赖平均规则（step 100 时 GT +1.05、DT +0.32、DR -0.83）；
  2. **Adam 动量遮蔽效应与 SGD 反超**：保存的 Adam 一阶动量把原始近乎正交的教师梯度（扣除零梯度惯性步后余弦 <0.01）强行对齐到 >0.83；在 PG 损失下，无动量 SGD 在三种平均规则上的四任务均值全部高于 Adam；
  3. **BF16 舍入制造“假稀疏”**：训练 500 步后约 97% 的 FP32 主权重发生改变，但舍入到 BF16 后仅 7%–11% 可见；单步 BF16 变动比例也几乎完全由 Adam 动量历史决定，与词表监督宽度无关；
  4. **梯度保真度 $\neq$ 任务收益**：Qwen 上 Top-64 交集梯度与全词表 KL 余弦 >0.999，但在数学准确率上相对 PG 呈现 DR +2.6 与 GT -2.1 的反向表现；SmolLM 上 98.56% 的平均覆盖仍掩盖尾部高达 24.54% 的相对梯度误差。

- **Rethinking OPD** — *Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe*（Li et al., 2026.04，[arXiv:2604.13016](https://arxiv.org/abs/2604.13016)）  
  剖析 OPD 的现象学规律与高概率词对齐机制，实证学生与教师的 Top-$k$ 交集监督在推理任务中已可恢复绝大部分完整 Student-Top-$k$ 收益。

- **The Many Faces of OPD** — *The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes*（Zhu et al., 2026.05，[arXiv:2605.11182](https://arxiv.org/abs/2605.11182)）  
  系统整理 OPD/OPSD 训练中的常见陷阱、Top-$k$ 反向 KL 截断偏差与推理框架（如 SGLang）逐位置词表查询接口约束。

- **OPD 参数几何与稀疏性** — *On the Geometry of On-Policy Distillation*（Shen et al., 2026.06，[arXiv:2606.07082](https://arxiv.org/abs/2606.07082)）& *Dense Supervision, Sparse Updates: On the Sparsity and Geometry of On-Policy Distillation*（Yu et al., 2026.06，[arXiv:2606.13657](https://arxiv.org/abs/2606.13657)）  
  刻画 OPD 参数更新的低维结构与表观稀疏性（阅读时建议对照 `2610.02179` 关于 FP32 主权重与 BF16 舍入差异的诊断）。

---

## 四、多教师路由与跨领域/跨架构选择

标准 MOPD 依赖 prompt 级领域标签将每条样本硬路由给单一对应专家；这一组工作试图打破静态硬路由与同词表前提。

- **MOPD-Router** — *MOPD-Router: Rethinking Teacher Routing in Multi-Teacher On-Policy Distillation*（2026.09，[arXiv:2609.30837](https://arxiv.org/abs/2609.30837)）  
  无需领域标签、也无需训练额外路由网络，在 **token 级**从完整教师池动态选择监督信号，既支持无标签混合语料，也挖掘跨领域教师之间的互补知识。

- **MT-SDPO** — *Learn from Whoever Is Right: Answer-Verified Multi-Teacher Distillation for Multi-Domain LLMs*（He et al., 2026.09，[arXiv:2609.02548](https://arxiv.org/abs/2609.02548)）  
  指出“领域专长仅在平均意义上成立”，在具体题目上匹配领域的教师未必答对而其他域教师可能答对。通过 Verifier 筛选真正答对的跨领域教师，提取清洗后的文字点评送给同词表 EMA 自教师执行特权上下文自蒸馏，同时突破硬领域标签与异构词表限制。

---

## 五、长程多轮 Agent OPD 与视野课程

在几十至上百轮工具调用的长程交互环境中，学生微小偏差逐轮累积会将轨迹推入冻结教师从未见过的 OOD 状态空间，使尾部监督信号退化为系统性上下文偏置。

- **TCOD** — *TCOD: Exploring Temporal Curriculum in On-Policy Distillation for Multi-turn Autonomous Agents*（Wang et al., 2026.04，[arXiv:2604.24005](https://arxiv.org/abs/2604.24005)）  
  在多轮 Agent 基准（ALFWorld、WebShop、ScienceWorld）上识别出 **Trajectory-Level KL Instability**（单轮 KL 随交互轮次递增乃至训练崩溃）；提出两种时间课程：由浅入深限制最大步数的 **TCOD-F2B**（MiniMax-M4 将其离散化为 Staged Horizon Expansion 并落地到 2.74T 模型），以及用教师成功前缀导航至临近终态、再由学生向后接管的 **TCOD-B2F**。

- **CARE-OPD** — *Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents*（Hou et al., 2026.11，[arXiv:2611.34756](https://arxiv.org/abs/2611.34756)）  
  针对长程 Agent 在线 rollout 成本过高的问题，改进前缀回放（Prefix Replay）管线：采样端采用 Student Roll-in 接 Teacher Continuation 以覆盖学生诱发的错误状态，训练端叠加教师置信度门控与基于终局成败的 Hindsight 证据回放，精准筛选高价值轮次。

---

## 六、行为脱节、遗忘与组合泛化边界

即便标量权重与优化超参调平，独立 RL 专家与底座学生之间的分布脱节，以及单域路由造成的组合泛化盲区，仍是 MOPD 的深层结构约束。

- **CoPD** — *Co-Evolving Policy Distillation*（Gu et al., NeurIPS 2026，[arXiv:2604.27083](https://arxiv.org/abs/2604.27083)）  
  统一剖析混合 RLVR（能力间分化代价）与先专后合 MOPD（师生行为脱节导致吸收率暴跌）的退化机理，量化证明学生吸收增益与初始师生 Top-$k$ 重合度 $\mathcal{O}_k$ 呈强线性正相关（$r = 0.89,\, R^2 = 0.79$）；提出周期性交替执行 `Branch RLVR ↔ Mutual OPD` 以维持高行为重合度。

- **Post-RL OPD 泛化局限** — *On the Generalization Limitation of On-Policy Distillation for Post-RL Consolidation*（Wang et al., 2026.11，[arXiv:2611.05609](https://arxiv.org/abs/2611.05609)）  
  揭示单域路由 MOPD 的“假性合版成功”：将代码与长文本专家合入同一学生后，各自单项指标均超越底座，但跨能力组合基准（如 `LongBench-v2 Code`）停留在底座水平且窄覆盖引发 OOD 遗忘；实证在 MOPD 中混入通用底座回放（Base Replay）能显著恢复 OOD 表现。

- **Transfer-Stratified OPD** — *Transfer-Stratified On-Policy Distillation for RL-Improved Reasoning Teachers*（2026.10，[arXiv:2610.05974](https://arxiv.org/abs/2610.05974)）  
  在数学推理上系统比较 GRPO 前后教师谱系、多尺度学生与多种 OPD 目标，指出教师自身强弱无法用单一标量预测其稠密蒸馏迁移效率，能力迁移具有明显的分层结构。

---

## 七、综合 Takeaway 与关键实证（仅供参考）

> **说明**：以下结论系基于上述 2026 年公开论文与工业技术报告的综合提炼；不同模型规模、词表分布、任务长度方差与算力预算下结论可能发生变化，**仅供参考**。

### 1. 范式定位：分域 RL + MOPD 已成主流，但单域合版并非终点
- **Takeaway**：面对跨领域梯度冲突与分布差异，一线旗舰模型普遍放弃单一混合 RL 池，转为“分域并行 RL 训强专家 $\rightarrow$ MOPD 统一合版”；但纯单域路由合版容易留下跨能力组合缺口与 OOD 遗忘，通常需要配合通用底座回放（Base Replay）与末端联合 RL 收口。
- **具体 Evidence**：
  - [DeepSeek-V4](https://arxiv.org/abs/2606.19348)、[Kimi K3](https://arxiv.org/abs/2607.24653)（`3 域 × 3 档 effort` 共 9 专家）、[MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（28 个领域专家，RL 总算力占预训练 21%）均采用分域专家 $\rightarrow$ MOPD 主线；
  - [arXiv:2611.05609](https://arxiv.org/abs/2611.05609) 实证将代码与长文本专家合版至 Qwen3-8B 后，各单项均超底座，但组合基准 `LongBench-v2 Code` 仍停留在底座水平（`44.00%`）；在蒸馏中混入底座回放后，OOD 基准 AIME25 `avg@8` 从 `60.83%` 升至 `67.50%`（`+6.67%`）。

### 2. 损失聚合：跨领域必须平衡有效 Token 占比，领域内慎用无保护的纯回复等权
- **Takeaway**：没有在所有任务上都最优的单一平均规则，但面向长短领域悬殊的真实基模合版，**跨领域必须做有效 token 占比配平（域内 `token-mean` / DT，或按监控有效 token 占比动态调采样权）**；同一长程领域内部则需警惕纯回复等权（DR）带来的极短样本高方差噪声与长回复梯度稀释。
- **具体 Evidence**：
  - [Open-MOPD](https://arxiv.org/abs/2608.19098)：当 Math/Code 平均约 `10.5K` token 而 IF 仅约 `409` token 时，全局 `token-mean`（GT）下占 20% prompt 的 IF 仅分得约 `1%` 梯度 token 而停滞，改用 Token-Share Balancing（等价于 DT）后显著恢复均衡；
  - [DN-MOPD](https://arxiv.org/abs/2609.35347)（附录 D.5）：采用回复等权（DR）时，IF 专家更高的反馈标准差（跨领域约差 `5.9×`）叠加极短样本高方差反而占据 `94%` 原始梯度，IF 半批梯度余弦从初始 `0.41` 跌至第 80 步的 `-0.07`（Math/Code 为 `0.89`/`0.88`）；
  - [From Gradients to Capabilities](https://arxiv.org/abs/2610.02179)：给出 DT 域内长度偏移的协方差恒等式 $\mathrm{Cov}_d(T, g)/\bar{T}_d$，并实测训练回复上限由 4K 增至 8K（step 100）时四任务均值变化为 GT `+1.05`、DT `+0.32`、DR `-0.83`；在 4K 下三种规则的 Adam 总均值极差仅 `0.06–0.28` 分。

### 3. 词表监督宽度：大基模首选单采样 Token + 裁剪，Top-$k$ 并非稳定收益项
- **Takeaway**：在同尺寸或强基座的大规模合版中，单采样 token 策略梯度（Sampled-Token PG）配合优势裁剪与单边重要性比率截断（如 CISPO）在通信开销和扩展性上最具优势；更宽的 Top-$k$ 词表监督在强模型上未必换来显著均值增益，其价值更集中在预测分布较平缓的跨尺度压缩场景。
- **具体 Evidence**：
  - [Kimi K3](https://arxiv.org/abs/2607.24653)（2.8T）与 [Nemotron 3 Ultra](https://arxiv.org/abs/2606.15007)（§3.3.5）均报告更宽词表监督相对单采样 token 未取得明显性能优势；[MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（2.74T）仅用单采样 token 差值 + 非对称 clip + 单边 CISPO 整合 28 专家；
  - [From Gradients to Capabilities](https://arxiv.org/abs/2610.02179)：Qwen3-1.7B 上 Top-64 交集梯度余弦 `>0.999`、概率覆盖 `>99.9%`，但四任务均值仅比 PG 高 `0.16–0.21` 分，且数学单项在 DR 下 `+2.6`、在 GT 下 `-2.1`；而在分布更散的 SmolLM3-3B 上，即便 Top-64 平均覆盖达 `98.56%`，尾部仍有 `3.65%` 前缀覆盖 `<90%`，造成 `2.16%–24.54%` 相对梯度误差。

### 4. 优化器动力学：在线 MOPD 宜主动调低一阶动量
- **Takeaway**：不同于固定离线数据集上的 SFT，在线 MOPD 的学生前缀分布持续移动；过高的一阶动量会滞留旧轨迹方向、放大异步滞后下的 overshoot 并掩盖不同教师的真实梯度分歧，调低动量系数是跨尺度成立的高收益调整。
- **具体 Evidence**：
  - [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（2.74T，Sec 6.3.3 & Fig 18）：Muon 默认 $\beta = 0.95$ 在第 10–20 步发生剧烈掉点（logprob gap 跌至 `-0.10`）且稳态平台仅停在 `-0.060`；降至 $\beta = 0.80$ 后稳态收敛至 `-0.048`，64 层 Router 的 100 步噪声随机游走位移缩至 `0.464×`（理论预测 `0.466×`）；
  - [From Gradients to Capabilities](https://arxiv.org/abs/2610.02179)（1.7B，Sec 4.2–4.3）：保存的 Adam 一阶动量使原本扣除零梯度惯性步后余弦 `<0.01` 的跨教师增量在更新步上呈现 `>0.83` 的表观对齐；在 PG 损失下，无动量 SGD 在 DR/DT/GT 三种平均规则下的四任务均值全部高于 Adam（DR `39.94` vs. `38.91`）。

### 5. 数值精度与训推对齐：低精度舍入会隐藏广泛更新并引发早期失敏
- **Takeaway**：BF16/FP4 等工作权重的表观稀疏性在很大程度上源于量化舍入掩盖了 FP32 主权重的细微变动；低精度 RL/OPD 既需要通过 QAT 从源头对齐训推数值路径，也需要注意低精度粗刻度吞掉早期小梯度更新的问题。
- **具体 Evidence**：
  - [From Gradients to Capabilities](https://arxiv.org/abs/2610.02179)（Sec 4.1 & 5.2）：MOPD 训练 500 步后约 `97%` 的 FP32 主权重偏离初始化（90% 能量集中在约 `34%–37%` 参数），而舍入至 BF16 后仅 `7%–11%` 显现变动（90% 能量集中在约 `4%–6%`）；且单步 BF16 变动率（`~0.14%`）即使在零梯度下也会由保存的 Adam 动量触发；
  - [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（Sec 2.4.2 & 6.2.2）：从 1M 中训练贯通至 RL/推理共享 FP4（MoE）+ FP8（Attn）QAT 方案以压低训推不一致；针对 FP4 吞小更新问题，采用高精度 SFT FP32 master 权重初始化或同步时启用随机舍入（Stochastic Rounding）改善早期收敛灵敏度。

### 6. 长程多轮 Agent OPD：应以时间课程替代从头全长蒸馏
- **Takeaway**：长程多轮交互中，学生早期微小偏差累积会把尾部上下文推入冻结教师的 OOD 区间，使尾部打分退化为系统性上下文偏置并在 token 聚合下稀释前期干净信号；先截断前缀对齐分布、再按域分段扩窗，兼具更高算力效率与更高收敛上限。
- **具体 Evidence**：
  - [TCOD](https://arxiv.org/abs/2604.24005)：在 ALFWorld / WebShop / ScienceWorld 上观察到逐轮攀升的 Trajectory-Level KL Instability，时间课程比常规 OPD 最高提升 `18` 分并减少最多 `32%` 训练时间；
  - [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（Sec 6.3.4 & Fig 19）：前缀截断阶段仅用全长 `10%–15%` GPU 小时即闭合 DeepSWE v1.1 / ProgramBench / AutomationBench 上 `≥80%` 差距，分段扩窗后在 `≤40%` 预算内追平或略超单域专家，而从头跑全长在 `>2.5×` 预算下仍在 DeepSWE v1.1 与 ProgramBench 上低于专家线；
  - [CARE-OPD](https://arxiv.org/abs/2611.34756)：通过 Student Roll-in + Teacher Continuation 与 Hindsight 终局证据筛选，在长程 SWE 任务上压缩 `45%` 耗时与 `44%` 动作数，同时精度从 `57.1%` 提升至 `59.5%`。

### 7. 吸收效率、动态调度与路由演进
- **Takeaway**：MOPD 的吸收效率强依赖师生初始行为重合度与全周期算力动态分配；脱离硬编码领域标签的细粒度动态路由与结果验证路由是值得关注的演进方向。
- **具体 Evidence**：
  - [CoPD](https://arxiv.org/abs/2604.27083)：实证学生有效吸收增益与初始师生 Top-$k$ 重合度 $\mathcal{O}_k$ 强线性正相关（$r = 0.89,\, R^2 = 0.79$）；
  - [Open-MOPD](https://arxiv.org/abs/2608.19098)、[$D^3$-MOPD](https://arxiv.org/abs/2608.24987) 与 [MiniMax-M4](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf)（Sec 6.3.5）：均表明各领域收敛速度高度异步，需依据实时 KL 残差或评测差距动态重配采样权重与数据混合比；
  - [MOPD-Router](https://arxiv.org/abs/2609.30837) 与 [MT-SDPO](https://arxiv.org/abs/2609.02548)：分别验证了无领域标签的 token 级多教师动态路由，以及基于客观 Verifier 挑选跨领域答对教师的文本反馈自蒸馏路线。
