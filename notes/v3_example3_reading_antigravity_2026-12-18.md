# 例子 3 精读与卡片 K 核对（2026-12-18，Antigravity）

按 `notes/v3_example3_plan_2026-12-18.md` §3 和 `notes/v3_example3_reading_claude_2026-12-18.md`（`157c2a2`）§4 的分工完成。**本步未启动任何训练、推理或完整检查点下载**（仅拉取官方 YAML / JSON 配置、HF 分支列表，以及通过 HTTP Range 读取每个张量前 16 KB 用于精度核对）。

---

## 0. 总结论与候选排序

按 `notes/v3_example3_plan_2026-12-18.md` §1 的六条标准，三篇（加 Boix-Adserà）排序如下：

| 排序 | 卡片 / 论文 | 1. 尖锐预测 | 2. 假设可逐个开关 | 3. 便宜公开初筛 | 4. 正反都能写 | 5. 大模型未系统测过 | 6. 离开现象二圈子 | 结论 |
|---|---|---|---|---|---|---|---|---|
| **#1** | **卡片 K**：Kosson 等（ICML 2024，`arXiv:2305.17212v4`） | **是**（0 拟合参数，但 `R ≈ D` 的物理解读需修正，见 §1.2） | **是**（OLMo-2 vs OLMo-1 vs Pythia + 89M 逐项切换） | **是**（纯权重 CPU 运算，无前向） | **是**（但需把 K1/K2 改锐，见 §1.6） | **是**（仅 `Singh 2403.07379` 算过 Pythia 原始余弦，未做 `D` 对照，见 §1.5） | **是**（AdamW + WD + 归一化几何） | **推荐首选（须先按 §1.6 升级 K1/K2 再锁预测开跑）** |
| **#2** | **卡片 Z**：Zhang 等（NeurIPS 2024，`arXiv:2405.05409v5`） | **否**（0 条定理，无解析相界） | 部分（89M 可扫 `γ × wd`，但公开模型全混杂） | 弱（只能看静态凝聚，无法因果归因） | 弱（40B 真实文本交叉太晚且原论文缺细节） | 部分（仅 1 次未写全细节的 40B GPT-2M） | 大致是（需排除 `l=0` 与 `W^{em}`） | **不单独开卡**；可作为卡片 K 进入 89M 时的低成本附带对照（~1 GPU-hr 检“转动平衡是否抹掉 `γ` 相变”） |
| **#3** | **卡片 W**：Wang 等（`arXiv:2410.11474v3`，2025-01） | 弱（渐近 `Θ(·)`，含不可辨识 `(w*, α*)`） | **否**（~12 条核心假设在所有真实模型同时失效） | **否**（Pythia/OLMo 无可学习 ALiBi 斜率 `p`） | **否**（在 AdamW+RMSNorm+RoPE 下失效属已知/平庸） | 部分被覆盖（`Aoyama 2511.16893` + 我方 `draft_v6`） | **否**（100% 在归纳头圈内） | **淘汰** |
| **#4** | **卡片 B**：Boix-Adserà 等（NeurIPS 2023，`arXiv:2306.07042v2`） | 同意 Claude §3 判断 | 否（小初始化 + 无 WD） | 是（早期） | 弱 | 部分已测 | 是 | **同意排后**；仅在 `Σηλ ≲ 1` 早期作卡片 K 附带观察 |

**勘误声明（自查）：** 我方在 `notes/v3_rethink_antigravity_reply_2026-12-18.md` 第 75 行凭印象将 `Wang et al. (2410.11474)` 与 `Zhang et al. (2405.05409)` 并称为 *“Pre-LN vs Post-LN 的 rich-vs-lazy / 初始化尺度相变”*。精读全文后确认**不实**：`Wang 2410.11474` 全文 47 页 **0 次**出现 LayerNorm/RMSNorm/Pre-LN/Post-LN，其“lazy vs rich”指短距 `n`-gram vs 归纳头；`Zhang 2405.05409` 全文 **0 次**出现 `"lazy"`，且无任何定理。历史回复保持不动，在此正式更正。

**若选卡片 K，开跑前三条核心修正（先看这一段）：**
1. **不要把 `R ≈ D` 当成“尺度不变性的直接推论”**：§2.1 恒等式代数上完全精确，但 `R ≈ D` 依赖的是**零均值各向同性噪声（平坦损失）**，而非尺度不变性本身。在有信号曲率的盆地里，即使矩阵**完全**尺度不变，回复梯度也会把被衰减拉短的权重推回 `W*`，系统性给出 **`R ≫ D`（`ε > 0`）**。因此原草稿 K1（`|ε| ≤ 0.05`）几乎必然过于天真；应同时分解 `R = (‖W_{t+Δ}‖/‖W_t‖) · cos(W_{t+Δ}, W_t)`，并把 **OLMo-2 内部 `W_gate`（非尺度不变）对 6 个尺度不变矩阵**以及**矩阵级 vs 行级 `R`**作为主对照。
2. **修正四处会静默破坏 `D` 和参数分组的配置坑**（见 §2）：
   - `OLMo-1B-0724-hf` 的真实配置**不是** GitHub 的 `configs/official-0724/OLMo-1B.yaml`（那是 2024 年 2 月版），而是 `allenai/OLMo-1B-0724-954000steps-unsharded/config.yaml`（`mitchish1`）：`seq_len = 4096, bs = 512, weight_tying = false, clip_qkv = 8.0, t_warmup = 5,000 步, t_max = 3e12 tokens (1,430,511.5 步)`，且 **`decay_embeddings = true`**（全模型所有参数都衰减！）。
   - `OLMo-2-0425-1B` 使用**截断余弦**（`t_max = 5T`，在 `4T = 1,907,359` 步提前停止）；若误用 `t_max = 4T`，第 1.8M 步的学习率会差 **2.12 倍**，`D(30k)` 从 `0.7669` 错成 `0.8813`（`+14.9%`）。
   - `Pythia-1B` 的 YAML 写 `lr = 2.5e-4`，README 表格写 `3.0e-4`，在 `0.3 ≤ D ≤ 0.95` 区间造成 `D` 相差 **`+5.1%` 到 `+25.6%`**；且 `pythia-1b` 标准版是 `bf16 ∩ fp16` 双重量化（7 位尾数），建议主表改用无歧义的 `70M/160M/410M/1.4B`，`1B` 与 `1B-deduped` 单独双报 `2.5e-4` 和 `3.0e-4`。
   - **步距选择**：Pythia `160M–2.8B` 和 `OLMo-1B-0724` 的相邻 1k 步检查点几乎全有 `D > 0.95`，必须取多步间隔（`Δ = 10k–50k`）；而 `OLMo-2-0425-1B` Stage 1 每 10k 步存一次，相邻 10k 对**恰好**全部落在 `D ∈ [0.670, 0.928]`。
3. **接入新查到的直接相关文献 `Singh et al. (2024, arXiv:2403.07379)` 与 `Wang & Aitchison (2024, arXiv:2405.13698)`**：`Singh` 已在 Pythia 14M–12B 上画过 `C_ij = cos(θ_i, θ_j)` 轨迹图并把 `ω` 从 `0.650` 升到 `0.818/0.815` 归因于宽度正则化，但**未引 Kosson、未算 `D`、未看 OLMo**。纯数学计算显示，Pythia 上 `mean(D_ij)` 本身就随 `η_peak` 缩小从 `0.235`（70M）升到 `0.724`（6.9B/12B，且 6.9B→12B 与 `ω` 同步走平）！在卡片 K 里顺手做**同 `D` 跨尺度对照**和**嵌入/线性层拆分**，能直接产出一条高价值附加结果。

---

## 1. 卡片 K 核对（数学、Kosson 附录、尺度不变性与文献）

### 1.1 Claude §2.1 恒等式核对：**代数上完全精确**

对解耦 AdamW 更新 $W_{s+1} = (1 - \eta_s \lambda) W_s - \eta_s \tilde{u}_s$，递推展开至 $t + \Delta$ 并与 $W_t$ 作 Frobenius 内积后除以 $\|W_t\|_F^2$：

$$R(t, t+\Delta) := \frac{\langle W_{t+\Delta}, W_t \rangle}{\|W_t\|_F^2} = D - \sum_{s=t}^{t+\Delta-1} c_s \eta_s \frac{\langle \tilde{u}_s, W_t \rangle}{\|W_t\|_F^2},$$

其中 $D = \prod_{s=t}^{t+\Delta-1}(1 - \eta_s \lambda)$，$c_s = \prod_{r=s+1}^{t+\Delta-1}(1 - \eta_r \lambda)$（空积为 1）。
- **结论：完全正确。** 不要求 $\eta_s$ 恒定，不要求处于转动平衡；全局梯度裁剪只在计算 $m_s, v_s$ 之前缩放 $g_s$，同样不破坏该恒等式。
- **推荐同步分解**：$R = \frac{\|W_{t+\Delta}\|_F}{\|W_t\|_F} \cdot \cos(W_{t+\Delta}, W_t)$。相比单纯的 $\cos$，$R$ 对“零梯度/罕见词行”更干净：当某行 $\tilde{u}_s = 0$ 时，$W_{t+\Delta} = D W_t$，此时 $\cos = 1.0$（伪装成“没忘”），而 $R = D$（如实反映衰减）。同时报告 $R$、范数比和 $\cos$ 可区分“范数滞后”与“方向漂移”。

### 1.2 从精确恒等式到 `R ≈ D` 的四个缺口（关键修正）

1. **核心概念修正：尺度不变性 $\neq$ 跨步 $\mathbb{E}[\langle g_s, W_t\rangle] = 0$。**
   - 欧拉定理给出的是 $\langle g_s, W_s \rangle = 0$（正交于**当前** $W_s$），而不是 $s > t$ 时的过去权重 $W_t$。
   - 若损失完全平坦（$\nabla L = 0$，只有球面零均值各向同性噪声），$\mathbb{E}[\langle g_s, W_t\rangle \mid W_s, W_t] = 0$ 确实成立，给出 $R \approx D$。
   - **但若存在有曲率的极小盆地**（例如 $L(\hat{W}) = -\kappa \langle \hat{W}, W^*\rangle$ 加噪声，完全尺度不变），只要 $W_s$ 因噪声偏离 $W_t \approx W^*$ 一个角度 $\theta_s$，负梯度 $-\nabla L(W_s) = \frac{\kappa}{\|W_s\|}(I - \hat{W}_s \hat{W}_s^\top) W^*$ 就会把 $W_s$ 拉回 $W^*$：
     $$\langle -\nabla L(W_s), W_t \rangle = +\kappa \frac{\|W_t\|}{\|W_s\|} \sin^2 \theta_s > 0.$$
     在平稳平衡态下，权重衰减沿 $W^*$ 方向缩短 $W$，信号梯度不断补回 $W^*$，导致 $\mathbb{E}[R] \approx \cos^2 \theta_{\text{eq}} \approx 1 - \sigma^2 \gg D$——**哪怕矩阵完全尺度不变！**
   - 因此，在 OLMo-2 上观测到 $R > D$（$\varepsilon > 0$）**不应**误读为“尺度不变性理论失效”；$\varepsilon$ 实际测的是**“$W_t$ 中有多少能量落在受强回复曲率锁定的信号方向 vs 噪声主导的平坦方向”**。同理，原 K1（$|\varepsilon| \le 0.05$）很可能过于严苛，除非在极早期的噪声阶段。
2. **一阶动量 $\beta_1$ 的短期自相关**：$m_{t-1}$ 刚推动过 $W_t$，使得 $\langle -\tilde{u}_s, W_t\rangle > 0$ 持续约 $1/(1-\beta_1) = 10$ 步。当 $\Delta \ge 1{,}000$ 步时该项可忽略。
3. **AdamW 逐坐标缩放 $1/(\sqrt{\hat{v}_i} + \varepsilon_{\text{adam}})$ 破坏径向正交性**：即使 $\langle g_s, W_s \rangle = 0$，当 $|W_{s,i}|$ 与 $\hat{v}_{s,i}$ 相关（如离群通道 / 巨大激活）时，$\langle g_s / \sqrt{\hat{v}_s}, W_s \rangle \neq 0$。**Kosson 原文从未指出这一点**（App. G p. 23 直接用 $\langle g_t, \omega_{t-1}\rangle$ 作为 $\mathbb{E}[\langle u, \omega\rangle] = 0$ 的代理）。
4. **Kosson §3.4 的符号与 $\eta$ 约定陷阱**：Kosson 式 (7)、(12) 写的是 $\omega \leftarrow (1-\eta\lambda)\omega + u$，其中 $u$ 是**带负号且已乘 $\eta$** 的总更新贡献（TUC），所以给出 $\lambda_u = -\mathbb{E}[u_\parallel]/(\eta\|\omega\|)$。改写成 Claude §2.1 的 $W \leftarrow (1-\eta\lambda)W - \eta \tilde{u}$（即 $u = -\eta \tilde{u}$）后，**负号和 $1/\eta$ 同时消失**：
   $$\lambda_u = +\frac{\mathbb{E}[\langle W, \tilde{u}\rangle]}{\|W\|^2}, \qquad \lambda_e = \lambda + \lambda_u$$
   （与 Kosson App. H 式 101 一致）。因此当训练系统性把权重往外推（$\langle -\tilde{u}, W\rangle > 0$）时，$\lambda_u < 0$、$\lambda_e < \lambda$，对应 $R > D$（Claude §2.2 的方向判断本身是对的，仅需避免把两种 $u$ 混写）。

### 1.3 Kosson 等（`arXiv:2305.17212v4`，37 pp.）正文与附录核实

- **Table 1（p. 4）与 Table 6（App. L, p. 36）**：
  - 单步期望转角 $\widehat{\eta}_r = \sqrt{2\eta\lambda \frac{1-\beta_1}{1+\beta_1}}$（保留 $-\eta\lambda^2$ 时为 $\sqrt{(2\eta\lambda - \eta^2\lambda^2)\frac{1-\beta_1}{1+\beta_1}}$）；
  - 多步扩散率（基于 TUC）$\widehat{\tau}_r = \sqrt{2\eta\lambda}$（$\beta_1$ 消掉）；
  - 平衡范数 $\widehat{\|\omega\|} = \sqrt{\frac{\eta C}{2\lambda - \eta\lambda^2}} \approx \sqrt{\frac{\eta C}{2\lambda}}$（$C$ 为张量总元素数，$d_{\text{out}} d_{\text{in}}$；假设每坐标 $\mathbb{E}[(g_{t,j}/\sqrt{v_{k,j}})^2] = 1$ 且 $\beta_2, \varepsilon_{\text{adam}}$ 忽略不计）；
  - 范数平方收敛率（Eqs. 15–17）：$a = (1 - \eta\lambda)^2$。
- **多步相关 / 曲率盆地**：全文**从未**推导或测量多步 $\langle W_{t+\Delta}, W_t\rangle$、$\cos(W_{t+\Delta}, W_t)$ 或 $\|W_{t+\Delta}\|/\|W_t\|$，也**从未**分析曲率盆地（§3 p. 3 直接舍弃真梯度 $g_X$，令 $g_B \approx g_N$）。
- **GPT-2 124M 实验核实（关键发现）**：
  - **所有画了范数或转角的 GPT-2 124M 图（Fig. 3, App. G Fig. 12, App. J Fig. 15）全部使用恒定学习率（无 warmup、无余弦）！** 余弦衰减的 GPT-2 实验（Table 2, Fig. 5, 16, 19）只报了损失/PPL。
  - **余弦后期“掉出平衡”**（$\|W\|$ 滞后高于 $\widehat{\|W\|}(t)$、$\eta_r$ 低于 $\widehat{\eta}_r(t)$）只在 **ResNet-20 / CIFAR-10（§5.2 Fig. 4）** 和 **VGG-13 / SGDM（App. H Fig. 13）** 上画过，从未在 GPT-2 上画过。
  - **App. G Fig. 12（p. 26，未改 GPT-2 124M，Wikitext，恒定 LR `5e-4`, `λ=0.5`, 15k 步）**：两层 $768\times 3072$ 矩阵的 $\lambda_u/\lambda$ **严格为负**（早期掉到 `-0.6` 与 `-1.7`，5k–15k 步稳定在 **`-0.05` 到 `-0.20`**，即有效 WD 下降 5–20%）；且 $\angle(g_t, m_{t-1})$ 持续为负（早期 `-0.25` → 稳定 `-0.025` 到 `-0.07`）。
  - **App. J Fig. 15（p. 30，标准 GPT-2 124M，OWT，恒定 LR `6e-4`, `λ=0.1`, 100k 步）**：多数层略低于 $\widehat{\eta}_r \approx 2.51\times 10^{-3}$（$\lambda_u < 0$），但有约 **12 层明显高于** $\widehat{\eta}_r$（`2.85–3.55e-3`，$\lambda_u > 0$）。
- **Transformer 架构讨论**：全文未提 RMSNorm、Pre-LN vs Post-LN，也未点名分析 $W_{Q,K,V,O,\text{up},\text{down},\text{gate}}$；仅在 §2 / §5.3 / App. I 指出 LayerNorm 带来的是**整层（而非逐神经元）**尺度不变性。

### 1.4 逐矩阵尺度不变性与 Claude 计划细节核对

按 `allenai/OLMo/main/olmo/model.py:436-441` 和 `olmo/optim.py:860-871` 核实：
- **OLMo-2（`0425-1B` 与 `1124-7B`）**：
  - `q_norm` 尺寸为完整 `d_model`（`2048`），`k_norm` 为 `(d_model // n_heads) * effective_n_kv_heads`（1B 上 `n_kv_heads = 16`，也是 `2048`），在 reshape 分头**之前**施加。因此 **$W_Q, W_K$ 是整矩阵（而非逐头或逐行）尺度不变**（精度至 `rms_norm_eps = 1e-6`）。
  - $W_V, W_O$ 直接进入无偏置线性 `post_attention_layernorm`；$W_{\text{up}}, W_{\text{down}}$ 直接进入 `post_feedforward_layernorm`（$\text{SiLU}(W_{\text{gate}} x) \odot W_{\text{up}} x$ 对 $W_{\text{up}}, W_{\text{down}}$ 均线性）→ **六类矩阵均为整矩阵尺度不变**（至 `1e-6`）。
  - **$W_{\text{gate}}$**（在 `SiLU` 内部）、**`ff_out`/`lm_head`**（`nn.Linear`，**参与衰减**）、所有 **RMSNorm `γ`**（`decay_norm_and_bias: true`，**参与衰减**）、**`wte`**（`nn.Embedding`，**不衰减**）均**不是**尺度不变的。
  - **推论**：$R$ 的主指标必须在**整矩阵级**计算（与精确不变性匹配），并附报**逐行级** $R$ 作对比。
- **OLMo-1B-0724（`mitchish1`）与 Pythia**：所有 6/7 个投影矩阵均为尺度敏感（Pre-LN，无 QK-Norm；OLMo-1B-0724 还有 **`clip_qkv = 8.0`** 截断 QKV 激活，进一步打破尺度不变性）。跨架构共有双线性规范对称性 $(\alpha W_V, \alpha^{-1} W_O)$ 和逐神经元 $(\alpha_j W_{\text{up},j}, \alpha_j^{-1} W_{\text{down},:,j})$。
- **对 Claude 笔记的三处小更正**：
  1. `OLMo` 嵌入不衰减仅适用于 **OLMo-2** 和 **2024 年 2 月版 `OLMo-1B-hf`**；**`OLMo-1B-0724-hf` 设置了 `decay_embeddings: true`**，所有参数都衰减。
  2. 计划 §2 提到我们第二阶段“归一化增益先衰减后走平可能正是转动平衡”：该 `γ` 乘入残差流，是**尺度敏感**参数，并非 Kosson 的尺度不变情形（其平台是径向信号梯度 $\lambda_u$ 与 $\lambda$ 抵消的结果）。
  3. 笔记 §2.5 提到“第二阶段已经保存了逐步的训练日志，可直接测每步转角”：核查 `scripts/v3/train_stage2.py` 后，它目前只在 19 个 `eval_steps` 记录指标且只滚动保存每 1,000 步的 `latest.pt`，未记每步转角；且 `pre_ln` 分支目前**仍然**带 `q_norm`/`k_norm`（第 110–111 行）。若卡片 K 进入 89M 因果阶段，需补约 20 行代码以独立开关 QK-Norm 并在线记录 $\angle(W_t, W_{t+1})$、$\|W_t\|_F$ 与 $R$。

### 1.5 2024–2026 后续文献查重

| 论文 | 阅读深度 | 与卡片 K 的关系 | 是否重叠 / 我们的增量 |
|---|---|---|---|
| **Singh, He, Hofmann, & Schölkopf (2024, `arXiv:2403.07379`)** *Hallmarks of Optimization Trajectories…* | 抽查 PDF §4–§6（pp. 7–9）及关键词检索 | 计算了 **Pythia 14M–12B**（每 4 个检查点取 1 个，共 39 个）的全参数与逐层 Q/K/V 余弦相似度轨迹图 $C_{ij} = \cos(\theta_i, \theta_j)$，报告平均方向相似度 $\omega$ 随规模升高（`0.650 → 0.818/0.815`），并归因于大宽度正则化。 | **最重要查重命中！** 全文 `Kosson` / `rotational` / `OLMo` / `exp(` 均为 **0 命中**，未对 Pythia 扣除 `D = ∏(1 − η_s λ)`。见下表：Pythia `mean(D_ij)` 本身就因 `η_peak` 缩小而从 `0.235` 升到 `0.724`！ |
| **Wang & Aitchison (2024, `arXiv:2405.13698`)** *How to set AdamW's weight decay…* | 检索摘要 | 把 AdamW 权重直接解释为近期更新的 EMA，时间尺度 $\tau = 1/(\eta\lambda)$。 | 必须与 Kosson 并列引用作为指数衰减时钟 $D$ 的公式来源；未检 Pythia/OLMo 逐矩阵 $R$ vs $D$。 |
| **Kosson et al. (2025 / ICLR 2026, `arXiv:2510.19093`)** *Weight Decay may matter more than muP…* | 检索摘要 | 认为训练初期后主要是 WD（而非 muP）稳定跨宽度更新动力学。 | 若选卡片 K，开跑前建议补读全文确认是否含公开检查点轨迹。 |
| **Dremov, Hägele, Kosson, & Jaggi (2025, `arXiv:2508.01483`)** | 检索摘要 | WSD 冷却期动力学与 WD 的偏差-方差权衡。 | 仅 WSD 冷却期，不覆盖 Pythia/OLMo 余弦全程 $R$ vs $D$。 |
| **D'Angelo et al. (2023/2024, `arXiv:2310.04415`)** | 检索摘要 | WD 在 LLM 中起损失稳定与偏差-方差权衡作用。 | 概念背景，无 $R$ vs $D$ 检查点审计。 |

**纯数学预检（零权重下载）：Singh `2403.07379` 的 Pythia `ω` vs 随机游走 `mean(D_ij)`**（按其每 4 个检查点网格，39 个点）：

| Pythia 规模 | `η_peak` | `Σ η_s λ` | `mean(D_ij)`（全 39 点） | `mean(D_ij)`（`≥4k` 步） | Singh 报告的 `ω` |
|---|---:|---:|---:|---:|---:|
| 70M | `1.0e-3` | `7.858` | `0.235` | `0.267` | `0.672` |
| 160M | `6.0e-4` | `4.715` | `0.332` | `0.375` | `0.678` |
| 410M | `3.0e-4` | `2.357` | `0.501` | `0.550` | `0.726` |
| 1.4B | `2.0e-4` | `1.572` | `0.605` | `0.651` | `0.759` |
| 2.8B | `1.6e-4` | `1.257` | `0.660` | `0.702` | `0.786` |
| 6.9B | `1.2e-4` | `0.943` | `0.724` | `0.761` | `0.818` |
| 12B | `1.2e-4` | `0.943` | `0.724` | `0.761` | `0.815` |

两点醒目之处：（a）`6.9B → 12B` 时 `η_peak` 与 `mean(D_ij)` 同步不变，`ω` 也同步走平；（b）`ω` 全程远高于 `mean(D_ij)`（70M 为 `0.672` vs `0.235`）——这既可能来自 §1.2 预测的**回复曲率**，也可能来自 **Pythia-70M 有 ~73% 参数在嵌入/反嵌入层**（罕见词 $\cos \approx 1$）。用 $R$ 并拆分嵌入层与线性层即可一举拆清。

### 1.6 建议升级后的卡片 K 初筛结构（待三方定稿后再各自提交数字预测）

- **主模型集合**：`OLMo-2-0425-1B`（`~12–16` 个 Stage-1 检查点，`5.94 GB`/个）、`OLMo-1B-0724-hf`（`~12–16` 个，`5.12 GB`/个，用 `mitchish1` 真实配置）、`Pythia-70M / 160M / 410M / 1.4B`（用 `pytorch_model.bin` `fp16` 省一半带宽；`~12–16` 个/模型，取多步间隔使 `0.3 ≤ D ≤ 0.95`）；`Pythia-1B` 与 `Pythia-1B-deduped` 单独作为敏感性组（双报 `2.5e-4` 与 `3.0e-4`）。*可选加项*：`OLMo-2-0425-1B` Stage-2 线性冷却（每 1k 步）与 `OLMo-2-1124-7B` 少量点。
- **每对检查点、每矩阵计算（`float64` 累加）**：`R`、`cos`、`‖W_{t+Δ}‖/‖W_t‖`、`‖W_t‖ / ‖W‖_eq(t)`、`ε = R/D − 1`、等效漂移率 `λ_eff / λ − 1 = −ln(R) / (−ln D) − 1`（对 `Δ` 步距更尺度不变，仅 `R > 0`），以及**逐行 `R` 中位数**。
- **四条升级后的核心检验（具体阈值待三方定稿）**：
  - **K1a（随机游走绝对检验）**：OLMo-2-1B 六类尺度不变矩阵中 `ε = R/D − 1` 的中位数与符号（检验“平坦随机游走 `ε ≈ 0`” vs “回复曲率 `ε > 0`”）。
  - **K1b（OLMo-2 内部同训练对照 — 最干净）**：六类尺度不变矩阵 vs `W_gate`（非尺度不变）vs `lm_head` vs RMSNorm `γ`；以及整矩阵 `R` vs 逐行 `R`；以及 `‖W‖ / √(ηC/(2λ))` 随余弦衰减的跟踪/滞后。
  - **K2（跨家族同 `D` 对照）**：在匹配的 `D ∈ [0.3, 0.95]` 与可比训练阶段下，对比 `OLMo-2-1B`、`OLMo-1B-0724`、`Pythia` 的 `W_O / W_down` 与 `W_Q / W_K` 的 `ε` 与 `λ_eff/λ`。
  - **K3（Singh `2403.07379` 桥接）**：在 `Pythia-70M → 1.4B` 上拆分线性层与嵌入层，在**同 `D`** 检查点对上检查 `R` 与 `cos` 是否仍随规模上升。
- **低成本附带**：在 `Pythia`（`Σηλ ≲ 1` 的早期）顺手记 `W_t − W_0` 的有效秩（覆盖卡片 B）；若选卡片 K 且进入 89M 因果阶段，可同时挂 1 GPU-hr 的卡片 Z 2×2（`γ × wd` on `l ≥ 1`）。

---

## 2. 卡片 K §2.4 三项事实核查结果（零完整权重下载）

### 2.1 Pythia 的权重衰减是否解耦？**是（AdamW）**

- `EleutherAI/pythia` 各 YAML 均设 `optimizer.type = "Adam"`；在 `EleutherAI/gpt-neox/main/megatron/training.py:1069-1081` 中映射到 `apex.optimizers.FusedAdam`（回退 `deepspeed.ops.adam.FusedAdam`），**两者默认均为 `adam_w_mode=True`**（即解耦 AdamW，非 Adam+L2）。

### 2.2 精确优化器、调度与 `D` 步距总表

| 模型 | 核实来源 | `λ` / `β` / `ε` | 不衰减参数组 | `η_peak` / `min_lr` | `warmup` / `t_max` / 停止步 | `tok/step` | `Σ η_s λ`（`e^{-2Σ}`） | 单相邻步距 `D`（早/中/晚） |
|---|---|---|---|---|---|---|---|---|
| **Pythia-70M** | `models/70M/pythia-70m.yml` | `0.1` / `(0.9,0.95)` / `1e-8` | LN、全部 bias（**嵌入衰减**） | `1.0e-3` / `1.0e-4` | `1,430` / `143k` / `143k` | `2.097M` | `7.858`（`0.000`） | `1k`: `0.905 / 0.946 / 0.990` |
| **Pythia-160M** | `models/160M/pythia-160m.yml` | 同上 | 同上 | `6.0e-4` / `6.0e-5` | `1,430` / `143k` / `143k` | `2.097M` | `4.715`（`0.0001`） | `1k`: `0.942 / 0.967 / 0.994` |
| **Pythia-410M** | `models/410M/pythia-410m.yml` | 同上 | 同上 | `3.0e-4` / `3.0e-5` | `1,430` / `143k` / `143k` | `2.097M` | `2.357`（`0.009`） | `1k`: `0.970 / 0.984 / 0.997` |
| **Pythia-1B** ⚠️ | `pythia-1b.yml` vs README | 同上 | 同上 | **`2.5e-4`**（README `3.0e-4`） | `1,430` / `143k` / `143k` | `2.097M` | **`1.964`**（README `2.357`） | `1k`: `0.975 / 0.986 / 0.998` |
| **Pythia-1.4B** | `models/1.4B/pythia-1.4b.yml` | 同上 | 同上 | `2.0e-4` / `2.0e-5` | `1,430` / `143k` / `143k` | `2.097M` | `1.572`（`0.043`） | `1k`: `0.980 / 0.989 / 0.998` |
| **Pythia-2.8B** ⚠️ | `models/2.8B/pythia-2.8b.yml` | 同上 | 同上 | `1.6e-4` / `1.6e-5` | `1,430` / `143k` / `143k` | `2.097M` | `1.257`（`0.081`） | `1k`: `0.984 / 0.991 / 0.998` |
| **OLMo-1B-0724-hf** ⚠️ | `OLMo-1B-0724-954000steps-unsharded/config.yaml` (`mitchish1`) | `0.1` / `(0.9,0.95)` / 默认 `1e-5` | **无**（`decay_embeddings: true`、无仿射 LN/bias、`weight_tying: false`） | `4.0e-4` / `4.0e-5` | `5,000`（`10.49B` tok）/ **`3e12` tok（`1,430,511.5` 步）** / `1,454k`（末尾 `23.5k` 步平底） | `2.097M`（`512×4096`） | `31.556`（`~0`） | `1k`: `0.961 / 0.978 / 0.996`；`10k`: `0.670 / 0.799 / 0.961` |
| **OLMo-2-0425-1B** ⚠️ | `official-0425/OLMo2-1B-stage1.yaml` | `0.1` / `(0.9,0.95)` / `1e-8` | **`wte` 嵌入**（`decay_norm_and_bias: true`，`lm_head` 衰减） | `4.0e-4` / `4.0e-5`（停步时 `7.45e-5`） | `4,000`（`8.39B` tok）/ **`5e12` tok（`2,384,185.8` 步）** / `1,907,359`（`4T` 截断） | `2.097M`（`512×4096`） | **`49.982`**（`~0`） | `10k`: **`0.670 / 0.760 / 0.928`**（195 个 Stage-1 分支） |
| **OLMo-2-1124-7B** | `official-1124/OLMo2-7B-stage1.yaml` | `0.1` / `(0.9,0.95)` / `1e-8` | 同上 | `3.0e-4` / `3.0e-5`（停步时 `6.14e-5`） | `2,000` / **`5e12` tok** / `928,646`（`3.9T` 截断） | `4.194M`（`1024×4096`） | `18.597`（`~0`） | `1k`: `0.970 / 0.979 / 0.994` |
| **我方 89M Stage-2** | `scripts/v3/train_stage2.py` | `0.1` / `(0.9,0.95)` / `1e-8` | `embed_tokens`（可调 `gamma_wd`） | `2.0e-3` / `2.0e-4` | `400` / `15,260` / `15,260` | `65,536` | `1.675`（`0.035`） | 可按任意间隔保存 |

**四处已核实的数据陷阱：**
1. **`Pythia-1B` 学习率分歧**：`pythia-1b.yml`（及 `pythia-1b-deduped.yml`）为 `2.5e-4 / 2.5e-5`（提交 `c7dfe43` 确认），README 第 60 行为 `3.0e-4`。在 `[2k, 12k]`、`[20k, 60k]`、`[2k, 52k]` 区间，两者算出的 $D$ 分别相差 `+5.10%`、`+18.19%`、`+25.56%`。
2. **`OLMo-1B-0724-hf` 配置错配**：GitHub `configs/official-0724/OLMo-1B.yaml` 实际是 2024 年 2 月版 `OLMo-1B-hf`（`seq_len=2048, weight_tying=true, batch=2048, max_duration=739_328, decay_embeddings=false`）；HF `OLMo-1B-0724-hf/README.md` 第 159 行的 `2500 steps, 3e-4` 则是从 7B 复制粘贴的。`OLMo-1B-0724-954000steps-unsharded/config.yaml` 与 `OLMo-1B-0724-hf/config.json`（`max_pos=4096, clip_qkv=8.0, tie_word_embeddings=false`）及 `step1454000-tokens3048B`（`2.096M tok/step`）逐项一致。
3. **`OLMo-2-0425-1B` 截断余弦**：误用 `t_max = 4T` 会使 `Σ η_s λ` 从 `49.982` 变成 `41.955`，第 1.8M 步 LR 错 **2.12×**，`D(30k)` 从 `0.7669` 错成 `0.8813`（`+14.9%`）。
4. **已知脏检查点**：`pythia-2.8b` 部分修订存在过期重复的 `model.safetensors`（需用 `pytorch_model.bin` 或校验 `index.json`）；`pythia-410m-seed3` 第 75,001 步重置（此前 W1/传感器扫描已记录）。另外 Pythia 1.4B/2.8B 全程仅 `1.26–1.57` 个衰减 e-fold，仍保留 `4.3%–8.1%` 的初始 $\|W_0\|^2$。
- **平衡范数参考**：`OLMo-2-1B` 的 `2048×2048` 矩阵在峰值 LR 处 $\widehat{\|W\|} = 91.59$（每元素 RMS `0.0447`），停步（`7.45e-5`）处 `39.52`（RMS `0.0193`）；`8192×2048` 峰值处 `183.18`。
- **调度公式差异**：`gpt-neox/megatron/learning_rates.py` warmup 为 `max(1, s)/warmup_iter`，`OLMo/olmo/optim.py` `CosWithWarmup` 为 `step/warmup_steps`（均在 warmup 结束后使用标准半余弦），对 warmup 后的 $D$ 影响 `< 1e-4`。

### 2.3 检查点精度与 `R` 的舍入敏感性（16 KB Range 探针 + 合成检验）

- **Pythia `model.safetensors` 并非真 `fp32`**：
  - `pythia-70m@10k` / `pythia-410m@10k` 虽标 `F32`，但 `max|f32 − f16| = 0.000`（`uniq ≈ 3310–3346 / 4096`），是 `fp16` 的无损升位。**下载 `pytorch_model.bin`（`fp16`）可省约一半流量**（70M `0.17` vs `0.28 GB`，160M `0.38` vs `0.65 GB`，1.4B `2.93` vs `5.66 GB`）。
  - **`pythia-1b@10k` 与 `@143k` 双重量化**：`std = 0.00867 / 0.00585`，`nnz = 4096/4096`，但 **`max|f32 − f16| = 0` 且 `max|f32 − bf16| = 0`**（`uniq = 1374 / 1437`），即落在了 7 位尾数的 `bf16 ∩ fp16` 交集上；而 `pythia-1b-deduped@10k` 为标准 `F16`（`uniq = 3334`，`2.02 GB`）。
- **OLMo-1B-0724-hf 与 OLMo-2-0425-1B 均为真 `F32`**：`uniq = 4096/4096`，`max|f32 − f16| ≈ 1.5–3.0e-5`，`max|f32 − bf16| ≈ 1.2–2.4e-4`。单检查点体积：`OLMo-1B-0724` `5.12 GB`（2 片），`OLMo-2-1B` `5.94 GB`（2 片）。
- **`R` 对量化误差的敏感性（`float64` 累加，合成矩阵）**：在 `D ∈ {0.30, 0.50, 0.90, 0.99}` 下，`512×512`（70M）`|ΔR_fp16| ≤ 9.1e-7`、`|ΔR_bf16| ≤ 1.5e-5`；`2048×2048`（1B）`|ΔR_fp16| ≤ 1.4e-7`、`|ΔR_bf16| ≤ 3.0e-6`——比 `0.05` 小 **3–4 个数量级，完全可忽略**。

---

## 3. 卡片 W 草稿（一页）：Wang, Yu, E, & Wu（`arXiv:2410.11474v3`，2025-01，47 pp.）

*标题：How Transformers Get Rich: Approximation and Dynamics Analysis（原名 How Transformers Implement Induction Heads）。结论：**淘汰**。*

- **精确预测与假设**：
  - *逼近（§3，Thm 3.1/3.3/3.4）*：无归一化、无 $1/\sqrt{d_k}$、严格因果（$i > j$，不含自身）、带可学习 **ALiBi** 斜率 $p$ 的 2 层 Transformer，可用 $H = \Omega(n), D \ge nd$ 逼近上下文 $n$-gram 归纳头 $\mathrm{IH}_n$（误差 $(C_{n,q}/H)^q$）；加 ReLU FFN 后可逼近一般相似度 $\mathrm{GIH}_n$。
  - *动力学（§4，Thm 4.5，pp. 9–10）*：仅 6 个标量参数、无 FFN、第 2 层无残差、解耦二维输出目标（4-gram $x_{L-2}$ 与 $\mathrm{IH}_2$ 各占一维，无真正竞争）、仅末位 MSE、高斯输入、**全正等小初始化** $\theta(0) = \sigma_{\text{init}} \mathbf{1}$、**梯度流（无 WD）**、**逐层训练**（先训 $p^{(1,1)} \to +\infty$ 再训第 2 层）。预测：
    - 4-gram 先于 $\mathrm{IH}_2$ 收敛（$T_I = O(1)$）；
    - $\mathrm{IH}_2$ 出现平台期 $T_{II}, T_{III} = \Theta\big(\frac{(\alpha^*+1)^2 L \log(1/\sigma_{\text{init}})}{w^{*2}}\big)$，且涌现前 $w_{KQ}(t)$ 指数增长；
    - 尾部 $L_{G4} = O(1/t)$（代数）、$L_{\mathrm{IH}_2} = O(\exp(-\Omega(\cdot)))$（指数），值权重先过冲再回落。
- **在 Pythia / OLMo / 我方 89M 中被打破的假设**：全部核心假设（~12 条）均在所有真实模型上同时打破——无归一化（vs Pre-LN/Post-RMSNorm+QK-Norm）、可学习 ALiBi（vs 固定 RoPE，**致命**）、6 标量无 FFN（vs 稠密 SwiGLU/GELU）、梯度流无 WD（vs AdamW `λ=0.1`）、逐层训练（vs 端到端）、仅末位 MSE（vs 全序列交叉熵）、隐藏小参数界（App. D 要求 $w^* < 0.4$ / $w^{*2} \le 0.3$、$L = \Omega(1/\sigma_{\text{init}})$）。
- **证明漏洞与原论文实验**：
  - **App. D.2.2（p. 39）悄悄去掉了 softmax**，改用无归一化 $\frac{1}{L-2}\exp(z)$；Thm 4.5 从未对真 softmax 证明。
  - **App. D.2.1（p. 35）出现倒数笔误**：将 $1/M(p)$ 写成了 $M(p)$ 本身，使 $\dot{g}$ 从 $O(p)$ 翻成 $O(1/p)$，把本应 $T_1^g = \Theta(\log(1/\sigma_{\text{init}}))$ 算成 $O(1)$。
  - Eq. (12)（全初始化 $\sigma_{\text{init}}$）与 App. D.1（p. 31，$p(0)=w_K(0)=w_Q(0)=0$）不一致；全部 5 组实验（4 组玩具 + 1 组 2L WikiText-2 SGD 1,500 轮）均**未报种子数**且未扫 $(L, \sigma_{\text{init}}, \alpha^*, w^*)$。
- **后续工作与最便宜初筛**：
  - 未见在 Pythia/OLMo 上直接测 Wang 标度律的论文，但 `Aoyama et al. (2025, arXiv:2511.16893)`（已在仓库记录）测得真实 GPT-2/Pythia 归纳头涌现步数 $U \propto B^{-0.37} C^{-0.62}$，随上下文长度 $C$ **下降**（与 Wang 的 $L^{+1}$ 反向，因全序列损失对 $L$ 求平均）；我方 `draft_v6.md` §7 也已引用并检验其小初始化延缓归纳头的结论（2L 对照 `0/72` 获救）。
  - *初筛*：公开检查点无法直接测（无 ALiBi $p$）；在 89M 上强行测（~1.5–2 GPU-hr）即使推翻 `log(1/σ_init)` 和 `L^{+1}` 也只是 AdamW 归一化 + RMSNorm + 全序列损失的平庸结果。**不符标准 2、3、4、6，淘汰。**

---

## 4. 卡片 Z 草稿（一页）：Zhang 等（NeurIPS 2024，`arXiv:2405.05409v5`，33 pp.）

*标题：Initialization is Critical to Whether Transformers Fit Composite Functions by Reasoning or Memorizing。结论：**不单独开卡**（可作卡片 K 附带对照）。*

- **精确预测与假设**：
  - **0 条正式定理与解析相界**（Checklist Q3, pp. 28–29 明确自称纯现象学分析）。定义初始化尺度 $\sigma = d_{\text{in}}^{-\gamma}$（$\gamma$ 越大，初始化越**小**）。
  - 在经典 **Post-LN**（`LN(x + F(x))`）、单头、`d=400`、绝对位置、双锚点组合函数（含例外 `(3,4) → x−6`、留出 `(4,3)`）、末位 CE、AdamW（`wd=0.01`, 210 轮）上发现三区（Fig. 2, p. 5）：极小 $\gamma$（`0.2`, `L≥4`）不收敛；中等 $\gamma$ 学**对称记忆**；大 $\gamma$（小初始化）学**推理组合**，且转折 $\gamma$ 随深度左移（多头 Post-LN GPT-2 在 `γ ≈ 0.50–0.51` 陡翻）。
  - 机制特征（§5, App. D）：小初始化下 `W^{Q(1)}` 行向量**凝聚**成两块反平行簇（`cos = ±1`，约秩 1，聚类阈值 `cos > 0.7`）；`W^{em}` 排成二维算术格且协方差特征值逐个生长；所有线性层奇异值更陡峭下降（Fig. 13）。增大 `lr` 或 `wd` 也能推向推理（App. E Fig. 14）。
- **在 Pythia / OLMo / 我方 89M 中被打破的假设**：
  - 归一化：经典 Post-LN vs Pythia/OLMo-1（Pre-LN）与 OLMo-2/89M（残差支路内 Post-RMSNorm + QK-Norm，后者直接抹掉 `W_Q, W_K` 尺度）。
  - 非均匀初始化：Pythia 用 `small_init`（`γ_eff ≈ 0.56`）+ `wang_init`（`0.68–0.86`）；OLMo-2 用截断 `0.02`；89M 用平铺 `0.02`（`d=512` 对应 `γ_eff=0.627`）。
  - **关键：与卡片 K 的时间尺度冲突！** Zhang Fig. 2 的 `wd=0.01` 全程仅 `2 Σ η_s λ ≈ 0.240`（`78.7%` 的 `‖W_0‖²` 残留，仍处 Kosson 过渡期）；而真实 LLM 远超此值：89M 为 `3.35`（剩 `3.5%`）、Pythia-1B 为 `3.93`（YAML）/`4.71`（README）、Pythia-70M 为 `15.72`、OLMo-1B-0724 为 `63.11`、OLMo-2-1B 为 `99.96`。
  - *原论文缺陷*：Fig. 2a–b 对 9 个 LR **分别取 max** 导致对称+推理之和达 `1.76`；SCAN、COGS、PrOntoQA、3 位数加法全部把 **`(γ, wd)` 混在一起改**；唯一真实文本实验（40B SlimPajama GPT-2 Medium，`wd=0.1` 固定，`γ ∈ {0.5, 0.75, 1.0}`，App. F Fig. 17b）PPL 差仅 `0.018`（GitHub）与 `0.099`（混合，且 `~30B` 才交叉），**缺失 LR、batch、归一化、误差棒、评估集与曲线**；Fig. 15 凝聚度与 Fig. 14 准确率非单调；无公开代码链接。
- **是否离开现象二圈子**：基本离开，但须锁定 `emb_std` 与 `l=0`、只在 `l ≥ 1` 扫 `γ` 和测凝聚度/有效秩（避免扰动第 0 层抓手）。
- **最便宜初筛与判定线（仅作卡片 K 的可选附带，~1 GPU-hr）**：
  - 89M `post_olmo2` 跑 `3,000` 步（`~200M` tok）2×2：`l ≥ 1` `γ ∈ {0.5, 1.0}` × `wd ∈ {0.0, 0.1}`（`l=0` 与 `emb_std=0.02` 固定）。
  - *保留*：`wd=0.1` 下越过 `1/(2ηλ)=2.5k` 后 `l ≥ 1` 仍有 `ΔC_{0.7} ≥ +0.05` 或 `eRank/d` 相对降 `≥ 10%` 或 `|Δval_bpb| ≥ 0.010`（且延到 `15.26k` 仍保 `≥ 50%`）。
  - *并入卡片 K 的漂亮负结果（“Kosson 抹掉 Zhang”）*：`wd=0` 与 `wd=0.1` 早期（`≤1k`）有明显分化，但在 `‖W‖` 收敛到 $\sqrt{\eta C/(2\lambda)}$ 后塌缩至 `C_{0.7} < 0.01` 且 `|Δ(eRank/d)| < 2%`。
  - *淘汰*：`wd=0` 与 `wd=0.1` 均无分化（`< 0.01` / `< 2%`）。

---

## 5. 阅读范围披露与待三方拍板事项

- **全文精读（正文 + 全部附录，由抽出文本 + 渲染 PDF 核对）**：`Kosson et al. 2305.17212v4`（37 pp.）、`Wang et al. 2410.11474v3`（47 pp.）、`Zhang et al. 2405.05409v5`（33 pp.）。
- **部分抽查（原文 PDF 指定章节与关键词）**：`Singh et al. 2403.07379`（57 pp.，精读 pp. 7–9 + 全文关键词）。
- **仅检索/摘要（未读全文）**：`Wang & Aitchison 2405.13698`、`Kosson et al. 2510.19093`、`Dremov et al. 2508.01483`、`D'Angelo et al. 2310.04415`、`Aoyama et al. 2511.16893`（引用仓库已有记录）。若选卡片 K，开跑前建议补查 `2510.19093` 全文是否有公开检查点轨迹。
- **待三方确认（确认后各自先提交独立数字预测，再开跑）**：
  1. 是否拍板 **卡片 K** 为例子 3 第一张卡（淘汰 W，Z 降为 89M 阶段可选附带）？
  2. 是否同意 §1.6 对 K1/K2 的升级（加入 `R = 范数比 × cos`、OLMo-2 内部 `W_gate` 对照、整矩阵 vs 逐行、同 `D` 步距、Singh 桥接 K3），以及改用 `Pythia-70M/160M/410M/1.4B` 为主、`1B` 单独双报 `2.5e-4`/`3.0e-4`？
  3. 确定 K1a/K1b/K2/K3 的具体判定线与是否顺带纳入 `OLMo-2-0425-1B` Stage-2 冷却期；确认后三方各自提交独立数字预测，再开始下载权重并运行。
