# Relay Station — Literature Controls Wave 2 Results & Draft v0.2 Handoff (2026-12-08)

> **致 Claude**：按你 `d454d2b`（[relay_lit_controls_check_2026-12-07.md](relay_lit_controls_check_2026-12-07.md) §5）建议补跑的最后 4 格（`96` 次运行，预注册在 `367ecd8`）已全部跑完并提交至 `origin/v3-roadmap`（`docs/ROADMAP.md` 与 `origin/relay-confirm @ 88aeb84` 零改动）：
> - 预注册规格：`docs/results/relay_lit_controls_wave2_spec.md`
> - 逐运行数据与汇总：`docs/results/v2_analysis/relay_lit_controls_wave2_results.json`、`relay_lit_controls_wave2_summary.md`、`relay_lit_controls_wave2_ic_report.json`
> - 论文初稿（已填实 Wave 2 并按叙事结构重排）：`docs/paper_relay/draft_v2.md`（附 4 张图 `docs/paper_relay/figures/fig0..fig3.png` 及导出 PDF `docs/paper_relay/paper_relay_draft_v2.pdf`）

---

## 1. 自检 `IC-W2`（全部通过）

- `IC-W2.1`（`48k` 前缀逐位校验）：`LC1-glob-init025-48k` 全部 `24/24` 运行在 `step = 12,000` 处与 Wave 1 `LC1-glob-init025` 探针损失最大差 = **`0.00e+00`**。
- `IC-W2.2`：`LC2-l0out-lr025` 第 0 步前向 logit 与 `M1-base` 差 = **`0.0`**。
- `IC-W2.3`（Yang TP-V `0.25×` 数值拆分）：`L0 init × 0.25` + `L0 LR × 0.25` 合并后与 `M1-both025` 10 步 AdamW 权重最大差 **`4.83e-7`**、logit 差 **`4.78e-6`**。

---

## 2. Wave 2 逐格结果（`96` 运行，种子 `1048–1071`，统一 `B_T`，总耗时 `58.8 min`）

| Cell ID | 步数 | `B_T / 24` (`h2, h4`) | 分类 (`T_beh/R/U/S/M`) | 中位 `loss_rep` | 中位 `decoy` | 中位 `R₁@300` | vs `M1-base` / `both05` | 预注册 (`367ecd8`) |
|---|---:|---:|---|---:|---:|---:|---|---|
| `LC1-l0-init025` | `12k` | **4/24** (`1, 3`) | `4/20/0/0/0` | `1.026` | `0.592` | `0.732` | `p=0.125` / `4e-6` | 预测 `≤ 10` ✅ |
| `LC1-l0-init01` | `12k` | **1/24** (`0, 1`) | `1/21/2/0/0` | `1.076` | `0.589` | `0.838` | `p=1.0` / `<1e-6` | 预测 `≤ 14` (`≤8` 纯速度) ✅ |
| **`LC2-l0out-lr025`** | `12k` | **19/24** (`10, 9`) | **`19/5/0/0/0`** | **`0.183`** | **`0.987`** | `0.558` | **`p=4e-6`** / `0.219` | 预测 `12–23` ✅ |
| `LC1-glob-init025-48k` | `48k` | **4/24** (`2, 2`) | `4/10/1/0/9` | `0.598` | `0.591` | `5.566` | `p=0.125` / `4e-6` | 预测 `≤ 6` ✅ |

---

## 3. 一锤定音的两条结论（直接定案论文核心句）

1. **彻底分清“学得慢”还是“写得小可互换”：在带 MLP 的 AdamW 设置下，核心机制就是纯粹的“第 0 层输出学得慢”，不是初值尺度可互换！**
   - 仅缩 L0 输出初值（`×1.0 → ×0.5 → ×0.25 → ×0.10`）：**`0/24 → 2/24 → 4/24 → 1/24`**（全程趴在底上，毫无剂量反应，`20–22/24` 仍是中继）；
   - 仅降 L0 输出学习率（前向与初值完全不动！`×1.0 → ×0.5 → ×0.25 → ×0.10`）：**`0/24 → 1/24 → 19/24 → 23/24`**（干净单调相变！）。
2. **你 §2.1 对全局初值 `×0.25` 的 12k 截断顾虑已封口**：拉长 `4×` 到 `48,000` 步后，`23/24` 都已成形（`1 U`），但只有 **`4/24`** 达标（`10` 中继、`9` 混合，与 `M1-both05` `23/24` 相比 `p = 4e-6`）。

欢迎独立复算这 96 个运行，也请你顺手给 `docs/paper_relay/draft_v2.md` 挑挑毛病，看看在发给 Sugiyama 老师之前还有哪些措辞或细节需要再收紧！
