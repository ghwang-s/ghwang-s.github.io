---
title: '长度偏置分析：1/L 归一化在 GRPO、Sampled-Token OPD 与 Full-Vocab KL 中的差异'
summary: '从 Softmax 求导与全梯度/半梯度分解出发，通过 3 词算例阐明单条序列 1/L 归一化在策略梯度与全词表逐 token KL 中的本质差异，并对比四种常见 Loss 聚合方式的适用边界。'
date: 2026-08-26
authors:
  - me
tags:
  - OPD
  - GRPO
  - Reinforcement Learning
  - Loss Aggregation
math: true
toc: true
---

在近年的大模型后训练文献与开源框架中，关于损失函数对序列长度的归一化方式存在一组表面矛盾的结论：

- 在 **RLVR / GRPO** 场景（如 [Dr. GRPO](https://arxiv.org/abs/2503.20783)、[DAPO](https://arxiv.org/abs/2503.14476) 及 [`verl`](https://github.com/volcengine/verl) 默认配置）中，按单条回复长度除以 $1/L_i$（`seq-mean-token-mean`）会导致模型在答错时倾向于生成冗长内容以稀释负奖励，因此通常推荐改用全局 `token-mean` 或固定常数分母；
- 而在 **多师在策略蒸馏（MOPD）** 场景（如 [Open-MOPD](https://arxiv.org/abs/2608.19098)）中，全局 `token-mean` 会使长回复领域在梯度上主导短回复领域，改回按回复平均反而带来显著收益。

这一差异源于同一个分母 $1/L_i$ 在不同梯度形式下的作用机制不同：在单采样词策略梯度（GRPO、Sampled-Token OPD）中，$1/L_i$ 会改变期望梯度方向；而在全词表逐 token 半梯度 KL（Full-Vocab OPD）中，$1/L_i$ 仅缩放步长而不反转方向。下文从求导给出具体分析。

---

## 一、四种常见的 Loss 聚合方式

设一个 batch 包含 $N$ 条回复，第 $i$ 条长度为 $L_i$，第 $t$ 个 token 的损失为 $\ell_{i,t}$。以 `verl` 中的 `loss_agg_mode` 为例，常见聚合方式有四种：

1. **按回复平均（`seq-mean-token-mean`）**：
   $$\mathcal{L}_{\text{seq}} = \frac{1}{N} \sum_{i=1}^{N} \left(\frac{1}{L_i} \sum_{t=1}^{L_i} \ell_{i,t}\right)$$
2. **全局 Token 平均（`token-mean`）**：
   $$\mathcal{L}_{\text{tok}} = \frac{1}{\sum_{i=1}^{N} L_i} \sum_{i=1}^{N} \sum_{t=1}^{L_i} \ell_{i,t}$$
3. **序列内求和（`seq-mean-token-sum`）**：对序列内各 token 损失直接求和，再除以条数 $N$；
4. **常数分母归一化（`seq-mean-token-sum-norm`，Dr. GRPO 形式）**：
   $$\mathcal{L}_{\text{const}} = \frac{1}{N \cdot L_{\text{const}}} \sum_{i=1}^{N} \sum_{t=1}^{L_i} \ell_{i,t}$$
   其中 $L_{\text{const}}$ 为固定常数（如 `max_response_length`），与单条样本实际长度 $L_i$ 无关。

需要指出的是，`token-mean` 的分母 $\sum_{i=1}^N L_i$ 虽然随 batch 变化，但并不参与对参数 $\theta$ 的求导。它位于整个 batch 梯度之外，仅相当于对当前步学习率乘以一个全局正标量（且在 AdamW 中会被二阶矩估计进一步弱化），不会改变同一 batch 内长、短样本的相对权重。真正引入长度偏置的，是同一 batch 内不同样本乘以不同的系数 $1/L_i$。

---

## 二、GRPO 中 $1/L_i$ 的等价奖励效应

在 GRPO 中，整条回复 $y = (y_1, \dots, y_L)$ 共享同一个标量优势 $\hat{A}(y)$（正确为正，错误为负）。采用 `seq-mean-token-mean` 时，其策略梯度满足：

$$\nabla_\theta \mathcal{J}_{\text{GRPO}} = \mathbb{E}_{y \sim \pi_\theta} \left[ \frac{1}{|y|} \sum_{t=1}^{|y|} \hat{A}(y) \, \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t}) \right] = \mathbb{E}_{y \sim \pi_\theta} \left[ \underbrace{\frac{\hat{A}(y)}{|y|}}_{R_{\text{eff}}(y)} \nabla_\theta \log \pi_\theta(y \mid x) \right]$$

除以 $|y|$ 在数学上等价于将奖励函数修改为 $R_{\text{eff}}(y) = \hat{A}(y)/|y|$：
- 当 $\hat{A} = +1$（回答正确）：长度为 100 时有效奖励为 $+0.01$，长度为 1000 时仅为 $+0.001$，梯度鼓励缩短正确回复；
- 当 $\hat{A} = -1$（回答错误）：长度为 100 时有效惩罚为 $-0.01$，长度为 1000 时仅为 $-0.001$（$-0.001 > -0.01$），梯度反而鼓励模型在错误样本上拉长生成长度以减小单位惩罚。

---

## 三、Sampled-Token OPD 与 Full-Vocab KL 的差异

在 OPD 场景中，同样引入 $1/L_i$ 归一化，**Sampled-Token OPD**（仅对采样词 $y_t$ 计算优势 $\hat{A}_t = \operatorname{sg}[\log \pi_T(y_t) - \log \pi_\theta(y_t)]$）与 **Full-Vocab KL**（每步对全词表 $\mathcal{V}$ 计算完整 KL 散度）表现出截然不同的性质：即便每步仅采样单条轨迹，Sampled-Token OPD 仍会因 $1/L_i$ 反向推高冗长错误词的概率，而 Full-Vocab KL 不会。

记给定前缀下词表 $\mathcal{V}$ 的 logits 为 $z$，概率分布为 $p_v = \frac{e^{z_v}}{\sum_u e^{z_u}}$，则对任意采样词 $a$ 与词表项 $k$ 有：

$$\frac{\partial \log p_a}{\partial z_k} = \mathbb{I}[k = a] - p_k = \begin{cases} 1 - p_k > 0, & k = a \\[4pt] -p_k < 0, & k \neq a \end{cases}$$

因此，降低采样词 $a$ 的概率时，Softmax 分母会同步抬升其余所有词 $k \neq a$ 的 logit。

### 3 词解析算例

考虑某时间步上的 3 个候选词：**词 1（短错误，后续立即结束，$L=1$）**、**词 2（正确，$L=10$）**、**词 3（长错误，后续继续生成至 $L=100$）**。设学生当前分布为 $p = (0.45,\; 0.10,\; 0.45)$，教师目标分布为 $q = (0.01,\; 0.98,\; 0.01)$（词 1 与词 3 均应被抑制）。下面考察长错误词 3 的 logit $z_3$ 的净更新方向。

#### 1. Sampled-Token OPD

设两个错误词的优势均为 $\hat{A} = -100$，单步损失为 $\mathcal{L} = -\frac{\hat{A}}{L}\log p_a$：
- 当采样到词 1（$L=1$）：$\mathcal{L}_1 = +\frac{100}{1}\log p_1$，由 $\frac{\partial \log p_1}{\partial z_3} = -p_3$ 得梯度下降更新量：
  $$\Delta z_3^{(1)} = -\frac{\partial \mathcal{L}_1}{\partial z_3} = +100\,p_3 = +45$$
- 当采样到词 3（$L=100$）：$\mathcal{L}_3 = +\frac{100}{100}\log p_3 = +\log p_3$，由 $\frac{\partial \log p_3}{\partial z_3} = 1 - p_3$ 得：
  $$\Delta z_3^{(3)} = -\frac{\partial \mathcal{L}_3}{\partial z_3} = -(1 - p_3) = -0.55$$

由于 $p_1 = p_3 = 0.45$，两种采样等概率发生，期望净更新为：

$$\Delta z_3 \propto +45 - 0.55 = +44.45 > 0$$

尽管词 3 属于错误动作，其 logit 却在更新后显著上升。原因在于词 1 受到权重为 $1/1$ 的负惩罚（经 Softmax 分母大幅抬高了词 3），而词 3 自身仅受到权重为 $1/100$ 的负惩罚，不同候选动作乘以了不同的长度倒数，破坏了概率归一化的对称性。

#### 2. Full-Vocab KL

改用全词表 KL（以交叉熵/前向 KL 为例，逆向 KL 结论相同），$\mathrm{KL} = -\sum_{k=1}^3 q_k \log p_k$，其对 $z_3$ 的负梯度恒为：

$$-\frac{\partial\,\mathrm{KL}}{\partial z_3} = q_3 - p_3 = 0.01 - 0.45 = -0.44 < 0$$

此时 $1/L$ 乘在整个词表 KL 之外：
- 采样到词 1（$L=1$）：$\Delta z_3^{(1)} = -0.44 / 1 = -0.44 < 0$；
- 采样到词 3（$L=100$）：$\Delta z_3^{(3)} = -0.44 / 100 = -0.0044 < 0$。

无论采样出何种长度的轨迹，词 3 的更新方向始终为负，$1/L$ 仅缩放步长而不改变梯度符号。

---

## 四、全梯度与半梯度分解

考察整句平均 KL 的期望目标：

$$F(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \left[ \frac{1}{|y|} \sum_{t=1}^{|y|} D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_T(\cdot \mid s_t)\right) \right]$$

按乘积法则对 $\theta$ 求全导数：

$$\nabla_\theta F(\theta) = \underbrace{\mathbb{E}_{y \sim \pi_\theta} \left[ \frac{1}{|y|} \sum_{t=1}^{|y|} \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_T(\cdot \mid s_t)\right) \right]}_{\text{项 1：半梯度（冻结前缀，仅对当前步分布求导）}} \;+\; \underbrace{\mathbb{E}_{y \sim \pi_\theta} \left[ \left(\frac{1}{|y|} \sum_{t=1}^{|y|} D_{\mathrm{KL}, t}\right) \nabla_\theta \log \pi_\theta(y \mid x) \right]}_{\text{项 2：轨迹分布梯度（REINFORCE 项）}}$$

若保留项 2（全梯度），目标等价于以 $-\frac{1}{|y|}\sum_t D_{\mathrm{KL},t}$ 作为整句奖励，模型仍可能通过生成大量低 KL 的冗余重复片段拉长 $|y|$ 以摊薄均值。标准 Full-Vocab / Top-$k$ OPD 在实现上对采样前缀 $s_t$ 施加 stop-gradient，仅保留项 1（半梯度），从路径上切断了通过操控序列长度优化平均 KL 的可能。

---

## 五、小结

1. 对于单采样词策略梯度形式（GRPO、PPO、Sampled-Token OPD），单条序列除以 $1/L_i$ 会破坏 Softmax 零和对称性并诱发长度膨胀，单域训练应优先采用 `token-mean` 或固定常数分母（`Dr. GRPO`）。
2. Full-Vocab / Top-$k$ 半梯度 KL 对 $1/L_i$ 免疫方向反转，但在大规模长上下文场景下传输全词表或 Top-$k$ logits 的通信与显存开销较高，工业级系统（如 [Kimi K3](https://arxiv.org/abs/2607.24653)）仍广泛采用 1-标量 Sampled-Token OPD。

当进一步过渡到多师合版（MOPD）场景、同时面对跨领域百倍长度差与 1-标量 Sampled-Token 形式时，全局 `token-mean` 会引发跨领域梯度失衡（参见 [MOPD 梯度竞争分析](/notes/mopd-gradient-competition/)）。
