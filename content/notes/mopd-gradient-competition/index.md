---
title: '多师在策略蒸馏（MOPD）中的梯度竞争：长度偏置、尺度失衡与统一目标'
summary: '针对多师在策略蒸馏（MOPD）中的标量梯度竞争，从跨领域长度差、log-ratio 刻度差与收敛速度差异三个层面展开分析，剖析 Open-MOPD、DN-MOPD 与 D³-MOPD 的适用边界，并给出一个零额外教师开销的统一损失目标。'
date: 2026-11-28
authors:
  - me
tags:
  - MOPD
  - OPD
  - Knowledge Distillation
  - Post-Training
math: true
toc: true
---

在单域 GRPO 与 1-标量 Sampled-Token OPD 中，全局 `token-mean` 可避免单条序列拉长 $L_i$ 稀释负惩罚的长度偏置（参见 [长度偏置分析](/notes/opd-grpo-length-bias/)）。

但在**多师在策略蒸馏（Multi-Teacher On-Policy Distillation, MOPD）**中——例如同时将数学推理、代码、Agent 与指令遵循（IF）多个专家蒸馏到同一学生底座——全局 `token-mean` 会引入显著的**跨领域梯度竞争（Gradient Competition）**。本文从三个正交维度拆解 MOPD 中的标量失衡，梳理 [Open-MOPD](https://arxiv.org/abs/2608.19098)、[DN-MOPD](https://arxiv.org/abs/2609.35347) 与 [D³-MOPD](https://arxiv.org/abs/2608.24987) 的机制与局限，并给出一个零额外教师前向开销的统一目标。

---

## 一、跨领域长度差与域内 `token-mean`

多专家合版中，不同领域的平均生成长度通常相差 1–2 个数量级：长思维链数学题常见 $5\text{k}\text{–}10\text{k}$ token，而常规指令遵循或简短问答往往仅 $50\text{–}150$ token。

若直接采用跨领域共享分母的**全局 `token-mean`**：

$$\mathcal{L}_{\text{global-tok}} = \frac{1}{\sum_{d=1}^{K} N_d^{\text{tok}}} \sum_{d=1}^{K} \sum_{t \in d} \ell_t$$

其中 $N_d^{\text{tok}}$ 为当前 batch 中领域 $d$ 的有效 token 总数。即使各领域按样本条数均匀配比，长回复领域的总 token 数仍可能是短回复领域的 50–100 倍，从而在共享参数梯度中占据绝大部分权重，导致短回复领域优化停滞（`Open-MOPD`）。

若直接退回**全局 `seq-mean`**（每条序列各自除以 $1/L_i$），则会产生两类副作用：其一，在 1-标量 Sampled-Token OPD 下重新引入单条序列长度偏置；其二，当同领域内出现极短样本（例如仅数个 token 的简短回答）时，$1/L_i$ 会将该样本的逐 token 梯度放大数十至上百倍，影响训练稳定性。

因此，更合理的聚合方式为**域内 `token-mean`（Domain-wise Token Mean）**：

$$\mathcal{L}_d = \frac{1}{N_d^{\text{tok}}} \sum_{t \in d} \ell_t$$

该形式同时满足两项性质：跨领域层面，每个领域以自身总 token 数归一化，消除了百倍长度差造成的权重倾斜；同领域内部，所有样本共享同一分母 $N_d^{\text{tok}}$，既不引入单条序列长度偏置，也避免极短样本产生梯度尖刺。

---

## 二、各领域 `log-ratio` 刻度差与归一化边界

对齐长度之后，不同领域的梯度范数仍可能存在数量级差异。将领域 $d$ 的 Sampled-Token OPD 梯度写为：

$$g_d = -\frac{1}{N_d^{\text{tok}}} \sum_{t \in d} A_t \,\nabla_\theta \log \pi_\theta(y_t \mid s_t), \qquad A_t = \operatorname{sg}\!\left[\log \frac{\pi_{T_d}(y_t \mid s_t)}{\pi_\theta(y_t \mid s_t)}\right]$$

提取领域内优势标准差 $\sigma_d = \mathrm{Std}_{t \in d}(A_t)$ 并记标准化优势 $Z_t = A_t / \sigma_d$，梯度范数近似分解为：

$$\|g_d\| \;\approx\; \sigma_d \cdot \left\| \mathbb{E}_{t \in d}\!\left[ Z_t \,\nabla_\theta \log \pi_\theta(y_t \mid s_t) \right] \right\|$$

结合 `DN-MOPD` 主文及附录 D.5 的实证结果，需要注意两点：

1. **$\sigma_d$ 的跨领域差异显著**：经不同强度 RL 训练得到的领域专家在输出分布锐度上差异很大，各领域 $\sigma_d$ 实测可相差约 `5.9×`；
2. **标准化后的期望项仍不可忽略**：即使按 $1/\sigma_d$ 归一化，不同领域剩余的 $\|\mathbb{E}[Z_t \nabla \log \pi_\theta]\|$ 仍存在约 `2.45×` 的固有差距（例如在 `DN-MOPD` 实验中，IF 领域在归一化后仍占据约 64% 的梯度份额，在 9B 模型上连续触及 `0.25` 下界裁剪）。

此外，在训练中后期持续按当前步 $\sigma_d(t)$ 做动态归一化存在**噪声放大风险**：当简单领域逐渐收敛、师生分布趋近一致时，其有效信号方差 $\sigma_d(t)$ 自然下降；若继续除以越来越小的 $\sigma_d(t)$，会将已收敛领域的残余采样噪声放大至与未收敛领域同等量级。

更稳妥的做法是在**训练初期（$t=0$ 首个或前若干 batch）利用 $\sigma_d(0)$（或结合 LM-head 的轻量梯度范数统计）标定固定的初始刻度权重 $w_d^{\text{scale}}$**，既完成初始量纲对齐，又保留后期已收敛领域的自然衰减。

---

## 三、收敛速度异步与动态采样调度

前两项处理单步更新的尺度公平，第三项对应训练全周期的算力分配：简单领域（如格式遵循、短对话）通常在较少步数内即逼近教师分布，而高难度领域（数学推理、复杂代码）则长期处于高 KL 区间。若全周期维持静态采样配比，后期大量在线 rollout 算力将消耗在已饱和领域上。

参考 `D³-MOPD` 的思路，无需引入额外教师前向，直接复用训练过程中已记录的域内 KL 残差，依据相对残差 $\widetilde{\mathrm{KL}}_d(t)$ 与下降速率离线异步更新采样权重 $p_d(t)$，使已饱和领域逐步让出采样预算，将算力集中分配至尚未收敛的领域。

---

## 四、零额外教师开销的统一 MOPD 目标

综合上述三层分析，可得到一个无需额外教师前向、无需驻留多份全参梯度、可直接接入异步 RL/OPD 框架的统一损失目标：

$$\mathcal{L}_{\text{batch}} = \sum_{d=1}^{K} p_d(t)\cdot w_d^{\text{scale}}\cdot\left(\frac{1}{N_d^{\text{tok}}}\sum_{t \in d} \ell_t\right)$$

三项因子的分工相互独立：

| 组成项 | 作用 | 设计依据 |
|---|---|---|
| $\frac{1}{N_d^{\text{tok}}}\sum_{t \in d} \ell_t$ | 域内 `token-mean` | 消除跨领域长度差异，同时避免全局 `seq-mean` 的极短样本梯度放大与单条序列长度偏置 |
| $w_d^{\text{scale}}$ | $t=0$ 固定初始刻度权重 | 对齐不同领域初始 `log-ratio` / 梯度量纲，避免中后期动态除 $\sigma_d(t)$ 放大残余噪声 |
| $p_d(t)$ | 离线异步采样进度权重 | 依据相对收敛残差动态分配 rollout 预算，提升后期训练效率 |

实际训练中，配合单 token 优势裁剪（如 [Kimi K3](https://arxiv.org/abs/2607.24653) 的 `clip(log-ratio, -R_max, R_max)`）及一定比例的通用底座回放（OPD Base Replay），可在较低工程开销下稳定控制标量幅度竞争与通用能力退化。

---

## 五、方法边界：标量权重与方向性冲突

上述公式解决的是正标量权重层面的幅度竞争。由于 $p_d(t)\cdot w_d^{\text{scale}} > 0$，标量加权仅改变各领域梯度向量的模长，无法改变共享参数层梯度之间的夹角。

当不同专家在共享参数上存在方向性梯度冲突（$\langle g_i, g_j \rangle < 0$）时，传统在线梯度投影方法（如 [PCGrad](https://arxiv.org/abs/2001.06782)、[CAGrad](https://arxiv.org/abs/2110.14048)、[Nash-MTL](https://arxiv.org/abs/2202.01017)）在超大规模模型上受限于两方面：其一，计算全局梯度内积需要同时保存 $K$ 份独立全参梯度（$O(K)$ 显存开销）；其二，经 AdamW 一阶动量与二阶矩各向异性缩放后，最终更新步大概率偏离无冲突安全锥（Gradient–Update Mismatch）。因此在当前大规模实践中，方向性冲突主要依赖输入条件解耦（如 `/think` 与多档 reasoning effort 标签）、高稀疏 MoE 与模态专属 Router 的架构隔离，以及同构场景下的权重空间去冲突合并热启动来缓解。
