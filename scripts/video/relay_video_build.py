"""Build the pages of a short explainer video on the relay study (one HTML page per language).

The page is a fixed 1920 x 1080 stage with ten scenes. ``setTime(t)`` shows the scene and the elements that are due at
time ``t`` (seconds), so a capture script can step through it frame by frame (``relay_video_capture.js``). Every
number on the slides is taken from the committed results: ``relay_confirm_results.json`` (first study),
``relay_confirm_phase2_results.json`` (second study), ``phase2_d1_48k_extension.json`` and the notes
``notes/relay_confirm_phase2_check_2026-11-30.md`` and ``notes/relay_literature_reading_2026-12-01.md``.

Usage: ``python scripts/video/relay_video_build.py OUT_DIR`` writes ``relay_en.html`` and ``relay_zh.html``.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

DUR = [7, 22, 22, 32, 32, 20, 34, 32, 34, 28]          # seconds per scene

T = {
 "en": {
  "font": '"Inter", "DejaVu Sans", sans-serif',
  "t0": "Phenomenon 2: a shortcut versus the textbook circuit<br>in a small Transformer",
  "s0": "What one week on the CPU server and a move to modern design showed,<br>and how much of it is new",
  "f0": "Weekly report · 1 December 2026 · about 4 minutes · pause whenever a slide has settings",
  "t1": "1 · The task: continue a repeated segment",
  "p1a": "Each sequence is a row of random tokens in which one segment appears twice.",
  "p1b": "Inside the second copy the next token is fully predictable, if the model can find the first copy.",
  "cap1": "The model reads up to the second D and must predict E. (Drawn short; real segments have 12 to 32 tokens.)",
  "set": "Settings",
  "k1": ["Vocabulary", "Sequence length", "Repeated segment", "Data", "Loss", "Chance level"],
  "v1": ["64 tokens", "64 positions", "one per sequence, length between 12 and 32", "new random sequences at every step",
         "cross-entropy on the next token; reported on the repeated part (“repeat loss”, in nats)", "ln 64 ≈ 4.2 nats"],
  "t2": "2 · The model: a two-layer Transformer",
  "p2a": "A layer lets every position <b>look back</b> at earlier positions (“attention”) and add what it finds to its own running vector.",
  "p2b": "Two layers means two rounds of looking back. The second round can use what the first round wrote.",
  "d2": ["token + position", "Layer 0 · attention (+ MLP)", "Layer 1 · attention (+ MLP)", "predict the next token", "each block <b>adds</b> its output<br>to a running vector"],
  "k2": ["Width", "Layers", "Attention heads", "Positions", "Normalisation", "Optimiser", "Baseline"],
  "v2": ["64", "2", "2 per layer or 4 per layer (half of the seeds each)", "learned absolute position vectors, added to the input",
         "LayerNorm before each block", "Adam, learning rate 1e-3, batch 32, 12,000 steps", "attention only, no MLP block"],
  "t3": "3 · Two ways to solve it, and a run picks one",
  "c3a": "Textbook circuit (“induction”)",
  "c3a1": "<b>Layer 0:</b> every position records which token came just before it.",
  "c3a2": "<b>Layer 1:</b> the current token D asks “where was D the previous token?” and copies what stands there: E.",
  "c3a3": "Matches by <b>content</b>, so it works at any distance. Repeat loss ≈ 0.2.",
  "c3b": "Positional shortcut (“relay”)",
  "c3b1": "Finds its way by <b>counting positions</b> instead of matching content.",
  "c3b2": "Layer 1 looks a fixed number of steps (about 11 = shortest segment − 1) away from the right place, and layer 0 passes the token along.",
  "c3b3": "Only partly right, because segment lengths vary. Repeat loss ≈ 1.1.",
  "b3": "Same model, same data, different random seed: one or the other, rarely in between. At the baseline 18 of 48 runs found the textbook circuit.",
  "q3": "Question: what decides which one a run falls into?",
  "t4": "4 · Study 1 on the CPU server: learning rate and batch size",
  "k4": ["Model", "Design", "Seeds", "Compute", "Protocol", "Checks"],
  "v4": ["baseline of slide 2 (attention only)", "76 configurations, 2,088 training runs",
         "24 per configuration (12 with 2 heads, 12 with 4); 24 more where the rule asked for it",
         "88-core CPU server, 882 core-hours", "outcome classes and decision rule committed to git before any run",
         "recomputed from the raw rows by a second AI; 30 runs re-trained on another machine, all agree"],
  "g4": "Runs that reached the content-matching circuit",
  "g4r": "learning rate", "g4c": "batch size",
  "r4a": "<b>Higher learning rate → shortcut.</b> At 2e-3 almost every run takes it.",
  "r4b": "<b>Larger batch → textbook circuit</b>, but more weakly: one doubling of the learning rate is offset by about three doublings of the batch.",
  "r4c": "Neither “lr / batch” nor “lr / √batch” fits. Formulas fitted earlier on 3 seeds did not survive.",
  "t5": "5 · Modern design, step 1: add the MLP block and the usual recipe",
  "p5a": "Real models have a second block in every layer (an MLP) and are trained with AdamW and a warm-up.",
  "p5b": "With these, the shortcut is no longer one of two outcomes. It is the only outcome.",
  "h5": "Runs that solve the task properly, out of 24 (2 layers, absolute positions, MLP of 4× width)",
  "l5": ["AdamW, lr 1e-3, weight decay 0.1, 200 warm-up steps, width 64", "Adam, lr 5e-4, no warm-up, width 64", "AdamW, lr 5e-4, weight decay 0.1, 200 warm-up steps, width 128"],
  "big5": "0 of 72",
  "big5s": "runs find the textbook circuit. All 72 take the shortcut (repeat loss 0.8 to 1.2).",
  "t6": "6 · The fix: let layer 0 write more quietly",
  "p6a": "During training we multiply what the two blocks of <b>layer 0</b> write into the running vector by a constant c.",
  "p6b": "Afterwards c is folded into the weights, so the final model is an ordinary Transformer.",
  "p6c": "With Adam this is exactly a c-times smaller start and a c-times smaller learning rate for that output matrix (Yang et al. 2022, Lemma J.1).",
  "h6": "Proper solutions out of 24 · first setting of slide 5",
  "l6": ["no scaling", "attention block only, c = 0.5", "MLP block only, c = 0.5", "both blocks, c = 0.5", "both blocks, c = 0.25"],
  "h6b": "Both blocks, c = 0.25, in the other two settings",
  "l6b": ["Adam, lr 5e-4, width 64", "AdamW, lr 5e-4, width 128 (never run before: blind test)"],
  "k6": ["Study 2", "Size", "Success means", "Decoy ratio"],
  "v6": ["predictions committed to git on 26 Nov, before the runs", "16 configurations × 24 new seeds (1048–1071) = 384 runs, same server",
         "repeat loss < 0.3 <b>and</b> decoy ratio ≥ 0.9, measured on 2,000 fixed test sequences",
         "probability of the right token where a look-alike token was planted ÷ where none was"],
  "big6": "0 of 72 → 91 of 96",
  "t7": "7 · Modern design, step 2: where the trap ends",
  "p7": "<b>RoPE</b> is the position scheme of current large models: positions enter as rotations inside attention, not as a vector added to the input.",
  "h7a": "2 layers, attention only", "l7a": ["absolute positions, lr 1e-3 (Study 1)", "RoPE, lr 1e-3", "RoPE, lr 2e-3"],
  "h7b": "2 layers, RoPE + MLP, lr 2e-3", "l7b": ["no scaling", "both blocks of layer 0, c = 0.25"],
  "h7c": "4 layers + MLP, lr 1e-3, 24,000 steps", "l7c": ["absolute positions", "absolute, layers 0 and 1 scaled, c = 0.5", "RoPE"],
  "n7c": "absolute positions after 48,000 steps: 17 of 24; 6 of the other 7 are still in the shortcut",
  "r7a": "With RoPE the trap mostly disappears by itself.",
  "r7b": "At 4 layers the scaling fix no longer helps (15 against 14).",
  "r7c": "So this is a phenomenon of small models with absolute positions, and we know where it stops.",
  "t8": "8 · How new is this?",
  "s8": "The 14 closest papers were read in full text this week.",
  "c8a": "Already in the literature",
  "l8a": ["Shortcut or induction as two outcomes: <i>Kawata et al. 2025</i>. They vary the data, not the optimiser.",
          "Two sub-circuits race, the early leader wins, outcomes split by seed: <i>Nguyen &amp; Reddy 2024; Gibson et al. 2026</i>.",
          "The circuit is assembled in stages: <i>Bietti et al. 2023; Hoogland et al. 2024; Singh et al. 2024</i>.",
          "Smaller initial weights give the generalising solution: <i>Zhang et al. 2024</i>, for all weights at once.",
          "Initial values decide which circuit wins: <i>Musat et al. 2026</i>."],
  "c8b": "Not found in those papers",
  "l8b": ["Scaling <b>only layer 0's outputs</b> turns the shortcut into the textbook circuit, and the attention and MLP blocks are not interchangeable (slide 6).",
          "The <b>boundary</b>: RoPE and depth remove the trap; the fix stops at 4 layers (slide 7).",
          "For <b>which</b> solution is reached, the learning rate matters more than the batch size (slide 4).",
          "Strength of evidence: two pre-registered studies, about 3,000 runs, 24 to 48 seeds per configuration."],
  "b8": "In one sentence: the framework is known. Our part is one concrete knob and its range of validity, confirmed on large samples.",
  "t9": "9 · Limits, and what comes next",
  "c9a": "Limits",
  "l9a": ["One synthetic task, small models.", "No mechanism yet: we know that it works, not why.",
          "Three published results point the other way (RoPE: Huang 2026; small initial weights: Wang 2024; learning rate: Zhang 2024). We have explanations, not experiments.",
          "The papers were read in full by an AI assistant. My own reading of the five closest is in progress."],
  "c9b": "Next",
  "l9b": ["<b>The deciding control:</b> shrink the initial weights of the whole model (Zhang's method). If that works equally well, our result is a special case of theirs.",
          "Two more cheap controls on the CPU server: change only the gradient of layer 0, and re-read our data with Kawata's diversity measure.",
          "Then a short workshop paper. A journal version (TMLR) only if the controls come out in our favour."],
  "end": "Summary: a real effect (0 of 72 → 91 of 96), a clear boundary (RoPE, 4 layers), a narrow but concrete claim to novelty.",
  "of": "of",
 },
 "zh": {
  "font": '"Inter", "WenQuanYi Zen Hei", sans-serif',
  "t0": "现象二：小 Transformer 里的“捷径”与“教科书电路”",
  "s0": "本周上 CPU 服务器、换成现代设计之后看到了什么，<br>以及其中有多少是新的",
  "f0": "周报 · 2026 年 12 月 1 日 · 约 4 分钟 · 带实验设置的页面可以随时暂停",
  "t1": "1 · 任务：续写一段重复出现的片段",
  "p1a": "每条序列是一串随机词元，其中有一个片段出现两次。",
  "p1b": "在第二次出现的片段里，下一个词元完全可以预测，前提是模型能找到第一次出现的位置。",
  "cap1": "模型读到第二个 D，要预测 E。（图里画短了；真实片段长 12 到 32 个词元。）",
  "set": "实验设置",
  "k1": ["词表", "序列长度", "重复片段", "数据", "损失", "随机水平"],
  "v1": ["64 个词元", "64 个位置", "每条序列一个，长度在 12 到 32 之间", "每一步都是新的随机序列",
         "对下一个词元的交叉熵；只在重复部分上报告（“重复损失”，单位 nat）", "ln 64 ≈ 4.2 nat"],
  "t2": "2 · 模型：两层的 Transformer",
  "p2a": "一层的作用是让每个位置<b>回头看</b>前面的位置（“注意力”），把看到的东西加到自己的累加向量上。",
  "p2b": "两层就是回头看两轮。第二轮可以利用第一轮写下的东西。",
  "d2": ["词元 + 位置", "第 0 层 · 注意力（+ MLP）", "第 1 层 · 注意力（+ MLP）", "预测下一个词元", "每个模块把输出<b>加</b>到<br>同一个累加向量上"],
  "k2": ["宽度", "层数", "注意力头", "位置", "归一化", "优化器", "基线"],
  "v2": ["64", "2", "每层 2 个或 4 个（各占一半种子）", "可学习的绝对位置向量，加在输入上",
         "每个模块之前做 LayerNorm", "Adam，学习率 1e-3，批量 32，12,000 步", "只有注意力，没有 MLP 模块"],
  "t3": "3 · 两种解法，每次训练落进其中一种",
  "c3a": "教科书电路（“归纳”）",
  "c3a1": "<b>第 0 层：</b>每个位置记下“我前面那个词元是谁”。",
  "c3a2": "<b>第 1 层：</b>当前词元 D 去找“前一个词元是 D 的位置”，把那里的词元抄过来：E。",
  "c3a3": "按<b>内容</b>匹配，所以距离多远都行。重复损失 ≈ 0.2。",
  "c3b": "位置捷径（“中继”）",
  "c3b1": "不按内容匹配，而是<b>数位置</b>。",
  "c3b2": "第 1 层去看离正确位置固定若干步（约 11 = 最短片段长度 − 1）的地方，再由第 0 层把词元转交过来。",
  "c3b3": "片段长度会变，所以只能对一部分。重复损失 ≈ 1.1。",
  "b3": "同一个模型、同样的数据，只换随机种子：要么这种要么那种，很少在中间。基线设置下 48 次里 18 次得到教科书电路。",
  "q3": "问题：是什么决定一次训练落进哪一种？",
  "t4": "4 · CPU 服务器上的第一轮：学习率与批量",
  "k4": ["模型", "规模", "种子", "计算", "流程", "核对"],
  "v4": ["第 2 页的基线（只有注意力）", "76 种配置，2,088 次训练",
         "每种配置 24 个（2 头 12 个，4 头 12 个）；规则要求时再加 24 个",
         "88 核 CPU 服务器，882 核小时", "结局分类和判定规则在运行之前提交到 git",
         "由另一个 AI 从原始数据重算；在另一台机器上重训 30 次，全部一致"],
  "g4": "得到“按内容匹配”电路的比例",
  "g4r": "学习率", "g4c": "批量",
  "r4a": "<b>学习率越大，越走捷径。</b>2e-3 时几乎每次都走捷径。",
  "r4b": "<b>批量越大，越得到教科书电路</b>，但作用弱得多：学习率翻一倍，大约要批量翻三倍才能抵消。",
  "r4c": "“学习率 / 批量”和“学习率 / √批量”都不符合。此前用 3 个种子拟合的公式没有通过检验。",
  "t5": "5 · 现代设计第一步：加上 MLP 模块和常用训练配方",
  "p5a": "真实模型的每一层还有第二个模块（MLP），训练时用 AdamW 和学习率预热。",
  "p5b": "加上这些之后，捷径不再是两种结局之一，而是唯一的结局。",
  "h5": "24 次里正确解出任务的次数（2 层，绝对位置，MLP 宽度为 4 倍）",
  "l5": ["AdamW，学习率 1e-3，权重衰减 0.1，预热 200 步，宽度 64", "Adam，学习率 5e-4，无预热，宽度 64", "AdamW，学习率 5e-4，权重衰减 0.1，预热 200 步，宽度 128"],
  "big5": "72 次里 0 次",
  "big5s": "得到教科书电路。72 次全部走了捷径（重复损失 0.8 到 1.2）。",
  "t6": "6 · 修复办法：让第 0 层“小声一点写”",
  "p6a": "训练时，把<b>第 0 层</b>两个模块写进累加向量的内容乘上一个常数 c。",
  "p6b": "训练结束后把 c 并入权重，所以最终得到的仍是普通的 Transformer。",
  "p6c": "在 Adam 下，这严格等价于那个输出矩阵的初值缩小 c 倍、学习率也缩小 c 倍（Yang 等 2022，引理 J.1）。",
  "h6": "24 次里的正确次数 · 第 5 页的第一种设置",
  "l6": ["不缩放", "只缩注意力模块，c = 0.5", "只缩 MLP 模块，c = 0.5", "两个模块都缩，c = 0.5", "两个模块都缩，c = 0.25"],
  "h6b": "另外两种设置下，两个模块都缩，c = 0.25",
  "l6b": ["Adam，学习率 5e-4，宽度 64", "AdamW，学习率 5e-4，宽度 128（此前从未跑过：盲测）"],
  "k6": ["第二轮", "规模", "“正确”的定义", "诱饵比"],
  "v6": ["11 月 26 日先把预测提交到 git，再运行", "16 种配置 × 24 个新种子（1048–1071）= 384 次，同一台服务器",
         "重复损失 < 0.3 <b>并且</b>诱饵比 ≥ 0.9，在 2,000 条固定测试序列上测量",
         "放了相似词元（诱饵）的位置上答对的概率 ÷ 没放的位置上答对的概率"],
  "big6": "72 次里 0 次 → 96 次里 91 次",
  "t7": "7 · 现代设计第二步：这个陷阱到哪里为止",
  "p7": "<b>RoPE</b> 是目前大模型用的位置方案：位置以“旋转”的形式进入注意力内部，而不是作为向量加在输入上。",
  "h7a": "2 层，只有注意力", "l7a": ["绝对位置，学习率 1e-3（第一轮）", "RoPE，学习率 1e-3", "RoPE，学习率 2e-3"],
  "h7b": "2 层，RoPE + MLP，学习率 2e-3", "l7b": ["不缩放", "第 0 层两个模块都缩，c = 0.25"],
  "h7c": "4 层 + MLP，学习率 1e-3，24,000 步", "l7c": ["绝对位置", "绝对位置，第 0、1 层都缩，c = 0.5", "RoPE"],
  "n7c": "绝对位置跑到 48,000 步：24 次里 17 次；其余 7 次里 6 次仍在捷径上",
  "r7a": "换成 RoPE，陷阱基本自己消失。",
  "r7b": "到 4 层，缩放这一招不再有用（15 对 14）。",
  "r7c": "所以这是“小模型 + 绝对位置”的现象，而且我们知道它在哪里停止。",
  "t8": "8 · 这些有多新？",
  "s8": "本周通读了最接近的 14 篇论文的正文。",
  "c8a": "文献里已经有的",
  "l8a": ["“捷径或归纳”两种结局：<i>Kawata 等 2025</i>。他们改的是数据，不是优化器。",
          "两个子电路赛跑，先起来的赢，结局随种子分成两类：<i>Nguyen 和 Reddy 2024；Gibson 等 2026</i>。",
          "电路分阶段装成：<i>Bietti 等 2023；Hoogland 等 2024；Singh 等 2024</i>。",
          "初始权重小，就学到可泛化的解：<i>Zhang 等 2024</i>，针对全部权重。",
          "初值决定哪个电路赢：<i>Musat 等 2026</i>。"],
  "c8b": "这些论文里没有读到的",
  "l8b": ["<b>只缩第 0 层的输出</b>就把捷径变成教科书电路，而且注意力模块和 MLP 模块不能互换（第 6 页）。",
          "<b>边界</b>：RoPE 和深度让陷阱消失；修复办法到 4 层失效（第 7 页）。",
          "对“走<b>哪条路</b>”而言，学习率比批量重要（第 4 页）。",
          "证据的强度：两轮预注册，约 3,000 次训练，每种配置 24 到 48 个种子。"],
  "b8": "一句话：框架是已知的。我们的部分是一个具体的旋钮和它的适用范围，并用大样本确认。",
  "t9": "9 · 局限与下一步",
  "c9a": "局限",
  "l9a": ["只有一个合成任务，模型很小。", "还没有机制：知道它有用，不知道为什么。",
          "有三项已发表的结果方向相反（RoPE：Huang 2026；小初值：Wang 2024；学习率：Zhang 2024）。我们目前只有解释，没有实验。",
          "这些论文的正文是 AI 助手读的。最接近的五篇我本人正在读。"],
  "c9b": "下一步",
  "l9b": ["<b>决定性的对照：</b>把整个模型的初始权重都缩小（Zhang 的做法）。如果同样有效，我们的结果就是他们的特例。",
          "另外两个便宜的 CPU 对照：只改第 0 层的梯度；用 Kawata 的多样性指标重读已有数据。",
          "然后写一篇短的研讨会论文。只有对照结果对我们有利，才扩成期刊版本（TMLR）。"],
  "end": "小结：效应是真的（72 次里 0 次 → 96 次里 91 次），边界清楚（RoPE、4 层），新意窄但具体。",
  "of": "/",
 },
}

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1920px;height:1080px;overflow:hidden;background:#f7f6f2}
body{font-family:FONT;color:#191919;--ink:#191919;--ink2:#5b5b5b;--line:#d9d7d0;--card:#ffffff;--good:#257de0;--bad:#f47230;--track:#e9e7e1}
.scene{position:absolute;inset:0;padding:64px 96px 96px;opacity:0}
h1{font-size:54px;line-height:1.18;font-weight:700;letter-spacing:-0.01em;text-wrap:balance}
.title h1{font-size:76px;margin-top:250px}
.title .sub{font-size:38px;color:var(--ink2);margin-top:40px;line-height:1.4}
.title .foot{position:absolute;left:96px;bottom:120px;font-size:26px;color:var(--ink2)}
p{font-size:32px;line-height:1.42;max-width:1720px}
.lead{margin-top:28px}
.cols{display:flex;gap:56px;margin-top:34px}
.col{flex:1;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:26px 30px}
.card h2{font-size:32px;font-weight:700;margin-bottom:12px;display:flex;align-items:center;gap:14px}
.dot{width:18px;height:18px;border-radius:50%;flex:none}
.card p,.card li{font-size:27px;line-height:1.4}
.card li{margin:0 0 12px 30px}
.set{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 28px}
.set h3{font-size:22px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin-bottom:8px}
.set table{border-collapse:collapse;width:100%}
.set td{font-size:25px;line-height:1.34;padding:5px 0;vertical-align:top}
.set td:first-child{color:var(--ink2);width:230px;padding-right:18px;white-space:nowrap}
.strip{display:flex;gap:6px;margin-top:30px}
.tok{width:68px;height:68px;border-radius:9px;background:#fff;border:1.5px solid var(--line);display:flex;align-items:center;justify-content:center;font-size:30px;font-weight:600;color:#8a8a8a}
.tok.seg{border-color:var(--good);color:var(--ink);background:#eaf2fc}
.tok.cur{outline:4px solid var(--ink);outline-offset:2px}
.tok.ans{border-style:dashed;border-color:var(--ink);color:var(--ink)}
.cap{font-size:26px;color:var(--ink2);margin-top:14px}
.bars{margin-top:8px}
.bars h4{font-size:26px;font-weight:600;margin:16px 0 8px}
.bar{display:grid;grid-template-columns:var(--lab,640px) var(--trk,560px) 140px;align-items:center;gap:18px;margin:8px 0}
.bar .lab{font-size:25px;line-height:1.25}
.bar .trk{height:30px;background:var(--track);border-radius:0 4px 4px 0;position:relative}
.bar .fill{position:absolute;left:0;top:0;bottom:0;background:var(--good);border-radius:0 4px 4px 0}
.bar .val{font-size:26px;white-space:nowrap;font-weight:700;font-variant-numeric:tabular-nums}
.note{font-size:24px;color:var(--ink2);margin:4px 0 0 4px}
.big{font-size:84px;font-weight:800;letter-spacing:-0.02em;font-variant-numeric:tabular-nums}
.bigs{font-size:30px;color:var(--ink2);margin-top:6px}
.grid{border-collapse:separate;border-spacing:6px;margin-top:6px}
.grid th{font-size:23px;font-weight:600;color:var(--ink2);padding:2px 8px}
.grid td{width:112px;height:74px;text-align:center;border-radius:8px;font-size:24px;font-weight:700;line-height:1.15;font-variant-numeric:tabular-nums}
.grid td small{display:block;font-size:17px;font-weight:500;opacity:.85}
.grid td.na{background:transparent;color:#b9b7b0;font-weight:400}
.res p{font-size:28px;margin-top:14px}
.flow{display:flex;flex-direction:column;align-items:center;gap:0;margin-top:6px}
.flow .bx{width:520px;padding:16px 20px;border-radius:12px;background:#fff;border:1.5px solid var(--line);font-size:27px;text-align:center}
.flow .bx.l{border-color:var(--good);background:#eaf2fc;font-weight:600}
.flow .ar{font-size:30px;color:var(--ink2);line-height:1.1}
.side{font-size:25px;color:var(--ink2);text-align:center;margin-top:14px;line-height:1.35}
.bottom{position:absolute;left:96px;right:96px;bottom:110px}
.bottom p{font-size:31px}
.q{font-weight:700;margin-top:10px}
.pill{display:inline-block;background:var(--ink);color:#fff;border-radius:12px;padding:16px 26px;font-size:30px;line-height:1.35;font-weight:600}
#nav{position:absolute;left:96px;right:96px;bottom:44px;display:flex;gap:8px;align-items:center}
#nav i{flex:1;height:6px;border-radius:3px;background:#dcdad3}
#nav i.on{background:var(--ink)}
#nav span{font-size:20px;color:var(--ink2);margin-left:14px;font-variant-numeric:tabular-nums}
svg text{font-family:FONT}
"""

JS = """
const DUR = %s; const START = []; let acc = 0; for (const d of DUR) { START.push(acc); acc += d; }
window.TOTAL = acc;
const scenes = [...document.querySelectorAll('.scene')];
const nav = document.getElementById('nav');
nav.innerHTML = DUR.map(() => '<i></i>').join('') + '<span></span>';
function clamp(x) { return Math.max(0, Math.min(1, x)); }
window.setTime = function (t) {
  let k = DUR.length - 1; for (let i = 0; i < DUR.length; i++) if (t < START[i] + DUR[i]) { k = i; break; }
  const local = t - START[k]; const sig = [k];
  scenes.forEach((s, i) => {
    const o = i === k ? clamp(local / 0.5) * clamp((DUR[k] - local) / 0.35 + (k === DUR.length - 1 ? 1 : 0)) : 0;
    s.style.opacity = o; if (i === k) sig.push(o.toFixed(2));
  });
  scenes[k].querySelectorAll('[data-at]').forEach(e => {
    const o = clamp((local - parseFloat(e.dataset.at)) / 0.6); e.style.opacity = o; sig.push(o.toFixed(2));
    e.style.transform = 'translateY(' + ((1 - o) * 10).toFixed(1) + 'px)';
  });
  scenes[k].querySelectorAll('.fill').forEach(e => {
    const host = e.closest('[data-at]'); const at = host ? parseFloat(host.dataset.at) : 0;
    const g = clamp((local - at - 0.2) / 0.9); const eased = 1 - Math.pow(1 - g, 3);
    e.style.width = (parseFloat(e.dataset.w) * eased).toFixed(2) + '%%'; sig.push(eased.toFixed(2));
  });
  [...nav.querySelectorAll('i')].forEach((b, i) => b.classList.toggle('on', i <= k));
  nav.querySelector('span').textContent = k === 0 ? '' : k + ' / ' + (DUR.length - 1);
  return sig.join(',');
};
if (new URLSearchParams(location.search).has('play')) { const t0 = performance.now(); (function f() { setTime((performance.now() - t0) / 1000); requestAnimationFrame(f); })(); }
else setTime(parseFloat(new URLSearchParams(location.search).get('t') || '0'));
"""


def settings(title: str, keys: list[str], vals: list[str], at: float) -> str:
    rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in zip(keys, vals))
    return f'<div class="set" data-at="{at}"><h3>{title}</h3><table>{rows}</table></div>'


def bar(label: str, k: int, n: int, of: str) -> str:
    return (f'<div class="bar"><div class="lab">{label}</div><div class="trk"><div class="fill" data-w="{100 * k / n:.2f}"></div></div>'
            f'<div class="val">{k} {of} {n}</div></div>')


def bars(title: str, items: list[tuple[str, int, int]], of: str, at: float, style: str = "") -> str:
    return f'<div class="bars" data-at="{at}" style="{style}"><h4>{title}</h4>' + "".join(bar(a, k, n, of) for a, k, n in items) + "</div>"


def strip() -> str:
    toks = list("qhxm") + list("ABCDE") + list("ptkwzr") + list("ABCD") + ["?"]
    cells = []
    for i, c in enumerate(toks):
        cls = "tok"
        if 4 <= i <= 8 or 15 <= i <= 18:
            cls += " seg"
        if i == 18:
            cls += " cur"
        if i == 19:
            cls += " ans"
        cells.append(f'<div class="{cls}">{c}</div>')
    return '<div class="strip">' + "".join(cells) + "</div>"


def arcs(kind: str) -> str:
    """A small picture of where layer 1 looks: the right place by content, or a fixed offset with a relay."""
    xs = [20 + 46 * i for i in range(17)]
    toks = list("xm") + list("ABCDE") + list("ptkw") + list("ABCD")
    seg = set(range(2, 7)) | set(range(11, 15))
    out = ['<svg viewBox="0 0 800 150" width="800" height="150" style="margin:6px 0 4px">']
    for i, (x, c) in enumerate(zip(xs, toks)):
        col = "#191919" if i in seg else "#9a9a9a"
        fill = "#eaf2fc" if i in seg else "#fff"
        stroke = "#257de0" if i in seg else "#d9d7d0"
        out.append(f'<rect x="{x}" y="92" width="40" height="40" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
                   f'<text x="{x + 20}" y="119" text-anchor="middle" font-size="20" font-weight="600" fill="{col}">{c}</text>')
    cur, right = xs[14] + 20, xs[6] + 20
    out.append(f'<rect x="{xs[14] - 3}" y="89" width="46" height="46" rx="8" fill="none" stroke="#191919" stroke-width="3"/>')
    if kind == "good":
        out.append(f'<path d="M{cur},86 C{cur},10 {right},10 {right},84" fill="none" stroke="#257de0" stroke-width="3.5"/>'
                   f'<path d="M{right - 8},72 L{right},86 L{right + 8},72" fill="none" stroke="#257de0" stroke-width="3.5"/>')
    else:
        far = xs[9] + 20
        out.append(f'<path d="M{cur},86 C{cur},22 {far},22 {far},84" fill="none" stroke="#f47230" stroke-width="3.5"/>'
                   f'<path d="M{far - 8},72 L{far},86 L{far + 8},72" fill="none" stroke="#f47230" stroke-width="3.5"/>'
                   f'<path d="M{far},140 C{far},150 {right},150 {right},138" fill="none" stroke="#f47230" stroke-width="3" stroke-dasharray="7 6"/>')
    out.append("</svg>")
    return "".join(out)


def heat(t: dict) -> str:
    data = {"5e-4": {8: (10, 24), 16: (17, 24), 32: (18, 24)}, "1e-3": {32: (18, 48), 64: (10, 24), 128: (33, 48)},
            "2e-3": {32: (0, 24), 128: (3, 24), 256: (5, 24)}}
    cols = [8, 16, 32, 64, 128, 256]
    ramp = ["#eef4fb", "#cfe2f7", "#a4c9f1", "#6fa9e8", "#3f8ae0", "#1f69c1"]
    rows = [f'<tr><th></th><th colspan="6" style="text-align:left">{t["g4c"]} →</th></tr><tr><th>{t["g4r"]} ↓</th>'
            + "".join(f"<th>{c}</th>" for c in cols) + "</tr>"]
    for lr, d in data.items():
        tds = []
        for c in cols:
            if c not in d:
                tds.append('<td class="na">·</td>')
                continue
            k, n = d[c]
            f = k / n
            step = min(5, int(f * 6))
            ink = "#fff" if step >= 4 else "#191919"
            tds.append(f'<td style="background:{ramp[step]};color:{ink}">{round(100 * f)}%<small>{k} {t["of"]} {n}</small></td>')
        rows.append(f"<tr><th>{lr}</th>{''.join(tds)}</tr>")
    return f'<table class="grid">{"".join(rows)}</table>'


def card(title: str, colour: str, body: str, at: float, extra: str = "") -> str:
    return f'<div class="card" data-at="{at}" style="{extra}"><h2><span class="dot" style="background:{colour}"></span>{title}</h2>{body}</div>'


def build(lang: str, dur: list[float] | None = None, cues: list[dict[float, float]] | None = None) -> str:
    """``dur`` and ``cues`` re-time the page for a narrated version: per scene, a length in seconds and a map from the
    built-in reveal times to new ones."""
    t, of = T[lang], T[lang]["of"]
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    s = []
    s.append(f'<section class="scene title"><h1>{t["t0"]}</h1><p class="sub" data-at="1.0">{t["s0"]}</p><p class="foot" data-at="2.2">{t["f0"]}</p></section>')
    s.append(f'<section class="scene"><h1>{t["t1"]}</h1><p class="lead" data-at="0.8">{t["p1a"]}</p><div data-at="2.5">{strip()}<p class="cap">{t["cap1"]}</p></div>'
             f'<p class="lead" data-at="6.0">{t["p1b"]}</p><div style="margin-top:34px;max-width:1500px">{settings(t["set"], t["k1"], t["v1"], 9.0)}</div></section>')
    d = t["d2"]
    flow = (f'<div class="flow"><div class="bx">{d[0]}</div><div class="ar">↓</div><div class="bx l">{d[1]}</div><div class="ar">↓</div>'
            f'<div class="bx l">{d[2]}</div><div class="ar">↓</div><div class="bx">{d[3]}</div></div><p class="side">{d[4]}</p>')
    s.append(f'<section class="scene"><h1>{t["t2"]}</h1><p class="lead" data-at="0.8">{t["p2a"]}</p><p class="lead" data-at="4.5">{t["p2b"]}</p>'
             f'<div class="cols"><div class="col" style="flex:0 0 600px" data-at="2.0">{flow}</div><div class="col">{settings(t["set"], t["k2"], t["v2"], 8.0)}</div></div></section>')
    good = f'{arcs("good")}<p>{t["c3a1"]}</p><p style="margin-top:8px">{t["c3a2"]}</p><p style="margin-top:8px">{t["c3a3"]}</p>'
    bad = f'{arcs("bad")}<p>{t["c3b1"]}</p><p style="margin-top:8px">{t["c3b2"]}</p><p style="margin-top:8px">{t["c3b3"]}</p>'
    s.append(f'<section class="scene"><h1>{t["t3"]}</h1><div class="cols"><div class="col">{card(t["c3a"], "#257de0", good, 1.0)}</div>'
             f'<div class="col">{card(t["c3b"], "#f47230", bad, 9.0)}</div></div>'
             f'<div class="bottom"><p data-at="18.0">{t["b3"]}</p><p class="q" data-at="22.0">{t["q3"]}</p></div></section>')
    s.append(f'<section class="scene"><h1>{t["t4"]}</h1><div class="cols"><div class="col" style="flex:0 0 880px">{settings(t["set"], t["k4"], t["v4"], 1.0)}</div>'
             f'<div class="col"><div data-at="8.0"><div class="bars"><h4>{t["g4"]}</h4></div>{heat(t)}</div></div></div>'
             f'<div class="res" style="margin-top:22px"><p data-at="14.0">{t["r4a"]}</p><p data-at="18.0">{t["r4b"]}</p><p data-at="23.0">{t["r4c"]}</p></div></section>')
    s.append(f'<section class="scene"><h1>{t["t5"]}</h1><p class="lead" data-at="0.8">{t["p5a"]}</p>'
             f'{bars(t["h5"], [(x, 0, 24) for x in t["l5"]], of, 4.0, "margin-top:40px;--lab:1010px;--trk:420px")}'
             f'<div data-at="9.0" style="margin-top:50px"><div class="big">{t["big5"]}</div><p class="bigs">{t["big5s"]}</p></div>'
             f'<div class="bottom"><p data-at="13.0"><b>{t["p5b"]}</b></p></div></section>')
    b6 = bars(t["h6"], list(zip(t["l6"], [0, 11, 0, 23, 22], [24] * 5)), of, 8.0, "--lab:410px;--trk:250px")
    b6b = bars(t["h6b"], list(zip(t["l6b"], [22, 24], [24, 24])), of, 16.0, "--lab:410px;--trk:250px")
    s.append(f'<section class="scene"><h1>{t["t6"]}</h1><div class="cols" style="margin-top:26px"><div class="col" style="flex:0 0 800px">'
             f'<p data-at="0.8" style="font-size:29px">{t["p6a"]}</p><p data-at="3.0" style="font-size:29px;margin-top:12px">{t["p6b"]}</p>'
             f'<p data-at="5.0" style="font-size:25px;margin-top:12px;color:var(--ink2)">{t["p6c"]}</p>'
             f'<div style="margin-top:22px">{settings(t["set"], t["k6"], t["v6"], 21.0)}</div></div>'
             f'<div class="col">{b6}{b6b}<div data-at="26.0" style="margin-top:26px"><div class="big" style="font-size:66px">{t["big6"]}</div></div></div></div></section>')
    w = "--lab:520px;--trk:380px"
    s.append(f'<section class="scene"><h1>{t["t7"]}</h1><p class="lead" data-at="0.8" style="font-size:28px">{t["p7"]}</p><div class="cols" style="margin-top:14px">'
             f'<div class="col" style="flex:0 0 1100px">{bars(t["h7a"], list(zip(t["l7a"], [18, 24, 17], [48, 24, 24])), of, 4.0, w)}'
             f'{bars(t["h7b"], list(zip(t["l7b"], [14, 23], [24, 24])), of, 10.0, w)}'
             f'{bars(t["h7c"], list(zip(t["l7c"], [14, 15, 24], [24, 24, 24])), of, 15.0, w)}<p class="note" data-at="19.0">{t["n7c"]}</p></div>'
             f'<div class="col res"><p data-at="22.0"><b>{t["r7a"]}</b></p><p data-at="24.5"><b>{t["r7b"]}</b></p><p data-at="27.0">{t["r7c"]}</p></div></div></section>')
    s.append(f'<section class="scene"><h1>{t["t8"]}</h1><p class="lead" data-at="0.8" style="color:var(--ink2);font-size:28px;margin-top:10px">{t["s8"]}</p>'
             f'<div class="cols" style="margin-top:22px"><div class="col">{card(t["c8a"], "#9a9a9a", li(t["l8a"]), 2.0)}</div>'
             f'<div class="col">{card(t["c8b"], "#257de0", li(t["l8b"]), 13.0)}</div></div>'
             f'<div class="bottom"><span class="pill" data-at="25.0">{t["b8"]}</span></div></section>')
    s.append(f'<section class="scene"><h1>{t["t9"]}</h1><div class="cols" style="margin-top:30px"><div class="col">{card(t["c9a"], "#f47230", li(t["l9a"]), 1.0)}</div>'
             f'<div class="col">{card(t["c9b"], "#257de0", li(t["l9b"]), 10.0)}</div></div>'
             f'<div class="bottom"><span class="pill" data-at="20.0">{t["end"]}</span></div></section>')
    if cues is not None:
        for i, m in enumerate(cues):
            s[i] = re.sub(r'data-at="([0-9.]+)"', lambda g: f'data-at="{m[float(g.group(1))]:.2f}"', s[i])
    css = CSS.replace("FONT", t["font"])
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>Relay study explainer</title><style>{css}</style></head><body>'
            + "".join(s) + f'<div id="nav"></div><script>{JS % (dur or DUR)}</script></body></html>')


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    for lang in T:
        (out / f"relay_{lang}.html").write_text(build(lang), encoding="utf-8")
        print("wrote", out / f"relay_{lang}.html", "total seconds", sum(DUR))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
