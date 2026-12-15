"""Narrated English weekly-report video for 15 December 2026: the early-race rule and its tests (v0.6 round).

Reuses the stage, styles and player of ``relay_video_build.py`` (1920 x 1080, ``setTime(t)``) and the local Piper voice
of ``relay_video_narrate.py``. Each revealed element carries ``data-at="@i@"``: it appears with narration segment ``i``
of its scene. Every number is taken from the committed notes ``notes/relay_wave7_s6_results_2026-12-11.md``,
``notes/v06_step3_and_expA_check_2026-12-15.md``, ``notes/v06_results_check_2026-12-14.md``,
``notes/v06_expA_and_bos_demean_check_2026-12-15.md`` and the abstract of ``docs/paper_relay/draft_v5.md``.

Usage: ``python scripts/video/v06_video.py VOICE.onnx OUT_DIR`` writes ``v06_en_narrated.html``, ``narration.wav`` and
``narration.txt``. Then capture frames with ``relay_video_capture.js`` and join with ffmpeg.
"""
from __future__ import annotations

import re
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_video_build as rb  # noqa: E402

LEAD, GAP, TAIL = 0.7, 0.5, 1.6
OF = "of"

EXTRA_CSS = """
.score{border-collapse:collapse;width:100%;margin-top:26px;background:#fff;border:1px solid var(--line);border-radius:14px}
.score th{font-size:22px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2);text-align:left;padding:14px 22px;border-bottom:1px solid var(--line)}
.score td{font-size:26px;line-height:1.3;padding:13px 22px;border-bottom:1px solid #ecebe6;vertical-align:middle}
.score td.r{white-space:nowrap;font-weight:700;font-variant-numeric:tabular-nums}
.score td.m{font-size:40px;font-weight:800;text-align:center;width:90px}
.ok{color:var(--good)} .no{color:var(--bad)}
.race text{font-size:24px}
.lane{font-size:25px}
.two{display:flex;gap:18px;justify-content:center}
.two .bx{width:300px !important;font-size:23px !important}
.bx.o{border-color:var(--bad) !important;background:#fdeee6 !important}
.three{display:flex;gap:34px;margin-top:30px}
.three .card{flex:1}
.three .card li{font-size:25px}
"""


def race_svg() -> str:
    """Two lanes racing toward the same positional shortcut."""
    o, b = "#f47230", "#257de0"
    return (
        '<svg class="race" viewBox="0 0 860 330" width="860" height="330">'
        '<line x1="40" y1="300" x2="700" y2="300" stroke="#5b5b5b" stroke-width="2"/>'
        '<path d="M690,292 L704,300 L690,308" fill="none" stroke="#5b5b5b" stroke-width="2"/>'
        '<text x="40" y="326" fill="#5b5b5b">training steps 0 → about 600</text>'
        f'<text x="40" y="60" fill="{o}" font-weight="700">Layer 0, through the direct path</text>'
        f'<line x1="40" y1="90" x2="560" y2="90" stroke="{o}" stroke-width="10" stroke-linecap="round"/>'
        f'<text x="40" y="180" fill="{b}" font-weight="700">Layer 1</text>'
        f'<line x1="40" y1="210" x2="560" y2="210" stroke="{b}" stroke-width="10" stroke-linecap="round"/>'
        '<rect x="600" y="40" width="250" height="220" rx="14" fill="#fff" stroke="#191919" stroke-width="2.5"/>'
        '<text x="725" y="100" text-anchor="middle" font-weight="700">the positional</text>'
        '<text x="725" y="132" text-anchor="middle" font-weight="700">shortcut</text>'
        '<text x="725" y="180" text-anchor="middle" fill="#5b5b5b">look 11–31</text>'
        '<text x="725" y="210" text-anchor="middle" fill="#5b5b5b">positions back</text>'
        f'<path d="M548,78 L572,90 L548,102" fill="{o}"/><path d="M548,198 L572,210 L548,222" fill="{b}"/>'
        "</svg>")


def scenes() -> list[str]:
    bars, card, settings = rb.bars, rb.card, rb.settings
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    s = []
    # 0 title
    s.append('<section class="scene title"><h1>Why does a run take the shortcut?<br>An early race, put to the test</h1>'
             '<p class="sub" data-at="@0@">Phenomenon 2, this week: a candidate rule, two causal tests, a scorecard</p>'
             '<p class="foot" data-at="@1@">Weekly report · 15 December 2026 · about 5 minutes · '
             'pause whenever a slide has settings</p></section>')
    # 1 recap
    flow = ('<div class="flow"><div class="bx">token + position</div><div class="ar">↓</div>'
            '<div class="bx l">Layer 0 writes its output</div><div class="ar">↓</div>'
            '<div class="two"><div class="bx o"><b>direct path</b>:<br>straight to the prediction</div>'
            '<div class="bx l">read by Layer 1</div></div><div class="ar">↓</div>'
            '<div class="bx">predict the next token</div></div>')
    w = "--lab:600px;--trk:300px"
    s.append('<section class="scene"><h1>1 · Where we were: the direct path of layer 0</h1>'
             '<p class="lead" data-at="@0@"><b style="color:var(--good)">Textbook circuit</b>: matches content, '
             'repeat loss ≈ 0.2. <b style="color:var(--bad)">Shortcut (relay)</b>: counts positions, repeat loss ≈ 1.1.</p>'
             f'<div class="cols"><div class="col" style="flex:0 0 680px" data-at="@1@">{flow}</div><div class="col">'
             + bars("Runs reaching the textbook circuit · new seeds · forward pass unchanged",
                    [("default setting", 0, 48), ("direct-path gradient × 0.25", 37, 48)], OF, "@2@", w)
             + bars("Layer 0's output learning rate × 0.1 (a variant of the 1 December fix)",
                    [("as is", 46, 48), ("direct-path gradient × 4", 0, 48)], OF, "@3@", w)
             + bars("Default setting, direct path blocked only in steps 0–999", [("blocked early, then normal", 20, 24)],
                    OF, "@3@", w)
             + "</div></div></section>")
    # 2 question
    s.append('<section class="scene"><h1>2 · The question this week</h1>'
             '<p class="lead" data-at="@0@" style="font-size:40px;margin-top:120px">The draft says <b>what</b> happens. '
             'A reviewer will ask <b>why</b>.</p>'
             '<p class="lead" data-at="@1@" style="font-size:40px">Is there a rule that predicts the outcome '
             'in settings we have not run yet?</p>'
             '<p class="lead" data-at="@2@" style="font-size:34px;color:var(--ink2);margin-top:60px">Plan: state a rule · '
             'write its predictions into git before the runs · test it on 24 new seeds per cell</p></section>')
    # 3 rule
    ing = li(["<b>A handle</b>: a part of its input that is the same for every token. With learned absolute positions "
              "it is about 50% of the input; with RoPE about 2%.",
              "<b>The direct path</b>, which turns that handle into a quick drop in the loss."])
    s.append('<section class="scene"><h1>3 · A candidate rule: an early race</h1>'
             f'<div class="cols" style="margin-top:40px"><div class="col" style="flex:0 0 880px">'
             f'<div data-at="@0@">{race_svg()}</div>'
             '<p data-at="@1@" style="font-size:29px;margin-top:22px">The first to capture it wins; then the winner pushes the '
             'other away. <b style="color:var(--good)">Layer 1 first → textbook circuit.</b> '
             '<b style="color:var(--bad)">Layer 0 first → shortcut.</b></p></div>'
             f'<div class="col">{card("Layer 0 can win only with two ingredients", "#f47230", ing, "@2@")}</div></div>'
             '</section>')
    # 4 test 1
    w = "--lab:470px;--trk:170px"
    set4 = settings("Settings", ["Model", "Training", "Seeds", "Textbook circuit"],
                    ["2 layers, RoPE, MLP, width 64", "AdamW, lr 1e-3, weight decay 0.1, 200 warm-up steps, 12,000 steps",
                     "24 new seeds per cell (1048–1071), half with 2 heads, half with 4",
                     "repeat loss < 0.3 and decoy ratio ≥ 0.9 (frozen earlier)"], "@0@")
    s.append('<section class="scene"><h1>4 · Test 1: the two ingredients, in RoPE models</h1>'
             '<p class="lead" data-at="@0@" style="font-size:28px">RoPE models have almost no handle. We add one by hand: '
             'a learnable constant vector added at every position (about half of layer 0\'s input), or a quarter of it.</p>'
             '<div class="cols" style="margin-top:18px"><div class="col">'
             + bars("Handle × direct path · textbook circuits",
                    [("no handle", 18, 24), ("no handle, direct path blocked", 24, 24), ("handle", 1, 24),
                     ("handle, direct path blocked", 23, 24)], OF, "@1@", w)
             + '</div><div class="col">'
             + bars("Compensation (direct-path gradient scaled) · predicted in advance",
                    [("quarter handle", 8, 24), ("quarter handle, gradient × 4", 0, 24), ("full handle", 1, 24),
                     ("full handle, gradient × 0.25", 19, 24)], OF, "@2@", w)
             + f'</div></div><div style="margin-top:26px;max-width:1500px">{set4}</div></section>')
    # 5 test 2
    w = "--lab:820px;--trk:300px"
    s.append('<section class="scene"><h1>5 · Test 2: a start token works as a handle</h1>'
             '<p class="lead" data-at="@0@" style="font-size:28px">Real language models put a start token at the front of every '
             'sequence. We added one to the RoPE model of slide 4 (same settings, same seeds).</p>'
             '<div class="cols" style="margin-top:14px"><div class="col" style="flex:0 0 1230px">'
             + bars("Runs reaching the textbook circuit",
                    [("RoPE, no start token", 18, 24), ("+ start token (21 of the rest take the shortcut)", 2, 24),
                     ("+ start token, direct path blocked", 24, 24)], OF, "@1@", w)
             + bars("Remove the shared average of the 64 token vectors after every step",
                    [("+ start token, average removed", 8, 24), ("+ start token, average removed, direct path blocked", 23, 24)],
                    OF, "@3@", w)
             + '</div><div class="col res">'
             '<p data-at="@2@" style="font-size:26px">With a start token, the token vectors grow a shared average during '
             'training: a handle the model builds by itself.</p>'
             '<p data-at="@2@" style="font-size:26px">Token-independent share of layer 0\'s input at step 800: '
             '<b>35%</b> with the start token, <b>7%</b> without.</p>'
             '<p data-at="@3@" style="font-size:26px">Removed, it grows back through layer 0\'s LayerNorm bias '
             '(steps 1,000–3,000).</p>'
             '<p data-at="@3@" style="font-size:22px;color:var(--ink2)">This explanation was found after the runs.</p>'
             '</div></div></section>')
    # 6 scorecard
    rows = [
        ("Quarter handle + direct-path gradient × 4 → shortcut (textbook ≤ 4 of 24)", "0 of 24", True, 1),
        ("Full handle + direct-path gradient × 0.25 → textbook returns (6 to 20 of 24)", "19 of 24", True, 1),
        ("Start token → textbook circuit survives (≥ 14 of 24)", "2 of 24", False, 2),
        ("Start token, average removed → textbook back to about 18 of 24", "8 of 24", False, 2),
        ("Quantitative race model: ≥ 70% of 68 earlier cells inside its 90% range, rank correlation ≥ 0.8",
         "37%, 0.56", False, 3),
        ("Pull turned toward the textbook circuit (alignment +0.51 instead of −0.05) → blocking no longer helps",
         "0 → 7 of 24", False, 4),
    ]
    trs = "".join(f'<tr data-at="@{c}@"><td>{p}</td><td class="r">{r}</td>'
                  f'<td class="m {"ok" if ok else "no"}">{"✓" if ok else "✗"}</td></tr>' for p, r, ok, c in rows)
    s.append('<section class="scene"><h1>6 · Scorecard: predictions committed to git before the runs</h1>'
             f'<table class="score"><tr data-at="@0@"><th>Prediction</th><th>Result</th><th></th></tr>{trs}</table>'
             '<div class="bottom" style="bottom:100px"><span class="pill" data-at="@5@">Held in all six conditions tested: '
             'blocking the direct path never reduced the textbook circuit.</span></div></section>')
    # 7 conclusion
    holds = li(["A qualitative rule: layer 0 needs a handle and the direct path; the first to capture the shortcut wins.",
                "Both ingredients are causal in RoPE models and compensate each other, as predicted.",
                "A start token is enough to create a handle (mechanism seen after the fact)."])
    fails = li(["A quantitative model of the race.",
                "Alignment of the early pull as the deciding factor (not supported; our data rule had a design flaw)."])
    nxt = li(["Close the mechanism work.",
              "Condense the paper from about 10,500 to about 7,000 words for TMLR; keep the long version.",
              "Real language models: untested. The start token may be the handle there; check later with public "
              "training checkpoints."])
    s.append('<section class="scene"><h1>7 · What this adds up to, and next steps</h1><div class="three">'
             + card("Holds", "#257de0", holds, "@0@") + card("Does not hold", "#f47230", fails, "@1@")
             + card("Next", "#5b5b5b", nxt, "@2@") + '</div>'
             '<div class="bottom" style="bottom:100px"><span class="pill" data-at="@3@">Your view, please: is TMLR right? '
             'Title: keep the current one, or “An Early Race for a Positional Shortcut Selects the Circuit in Small '
             'Transformers”?</span></div></section>')
    return s


NARRATION = [
    ["This is my weekly report on phenomenon two. Last time, we saw that a small Transformer can fall into a shortcut, "
     "instead of the textbook circuit.",
     "This week, I looked for the rule behind it, and I tested that rule. Part of it held, and part of it failed."],
    ["A quick reminder. The textbook circuit matches content. The shortcut counts positions, and is only partly right.",
     "What layer zero writes reaches the prediction in two ways: straight through, which we call the direct path, "
     "and through layer one.",
     "We already knew that early in training, the direct path pulls layer zero into the shortcut. Weakening only its "
     "gradient, with the forward pass unchanged, gives the textbook circuit in thirty-seven of forty-eight new seeds, "
     "instead of zero.",
     "Making it four times stronger does the opposite. And blocking it only for the first thousand steps is enough: "
     "twenty of twenty-four."],
    ["The draft says what happens. But a reviewer will ask why.",
     "Is there a rule that predicts the outcome in settings we have not run yet?",
     "So the plan was: state a rule, write its predictions into git before the runs, and test it on new seeds."],
    ["Here is the rule. Early in training, layer zero and layer one race for the same positional shortcut: "
     "looking a fixed distance back.",
     "The first to capture it wins, and then pushes the other one away. If layer one wins, the run ends in the textbook "
     "circuit. If layer zero wins, it ends in the shortcut.",
     "Layer zero can only win with two ingredients. First, a handle: a part of its input that is the same for every "
     "token. With learned absolute positions, this is about half of the input. With rope, only about two percent. "
     "Second, the direct path, which turns that handle into a quick drop in the loss."],
    ["Test one uses rope models, which have almost no handle. We give them one by hand: a constant vector, added at "
     "every position. The settings are in the box.",
     "Without a handle, eighteen of twenty-four runs find the textbook circuit. With the handle, only one does. "
     "Block the direct path, and it comes back: twenty-three. So both ingredients are needed.",
     "Then the compensation test, predicted before the runs. A quarter-size handle with a four times stronger "
     "direct-path gradient: zero of twenty-four. The full handle with a weaker direct-path gradient: nineteen. "
     "One ingredient can make up for the other, as the rule says."],
    ["Test two asks whether something in real language models can play the role of the handle. Real models put a "
     "start token at the front of every sequence, so we added one.",
     "The textbook circuit drops from eighteen to two of twenty-four, and twenty-one runs take the shortcut. "
     "Blocking the direct path brings all twenty-four back.",
     "Looking inside, the token vectors grow a shared average during training. That shared part is a handle the model "
     "builds by itself. At step eight hundred, it is thirty-five percent of layer zero's input, against seven percent "
     "without the start token.",
     "When we remove that average after every step, the textbook circuit only recovers to eight. The handle grows back "
     "through layer zero's normalisation bias. Blocking the direct path still gives twenty-three. This explanation was "
     "found after the runs."],
    ["Here is the scorecard. Every prediction was committed to git before the runs.",
     "The two compensation predictions held.",
     "Two predictions about the start token failed. I expected it to leave the textbook circuit intact, and did not "
     "foresee that a handle can grow during training.",
     "A quantitative model of the race failed its bar. Only thirty-seven percent of sixty-eight earlier cells fell "
     "inside its ninety percent range, and a simple one-number baseline did better.",
     "And the idea that the direction of the early pull decides the outcome was not supported. When we turned the pull "
     "toward the textbook circuit, blocking still helped. Our data rule for that test also had a design flaw, so we "
     "only say: not supported.",
     "One fact held in every condition we tried: blocking the direct path never reduced the textbook circuit."],
    ["So, what holds is a qualitative rule. Layer zero needs a handle and the direct path, and the first to capture the "
     "shortcut wins. Both ingredients are causal, and they compensate each other, as predicted.",
     "What does not hold is a quantitative model, and the alignment idea.",
     "So I will close the mechanism work here, and condense the paper from about ten thousand five hundred to about "
     "seven thousand words, for T M L R. Real language models are untested. The start token may be the handle there, "
     "which a later check with public training checkpoints could test.",
     "I would like your view on two things: whether T M L R is the right venue, and the title."],
]


def build(durations: list[float], starts: list[list[float]]) -> str:
    body = []
    for k, sc in enumerate(scenes()):
        used = {int(x) for x in re.findall(r"@(\d+)@", sc)}
        assert used <= set(range(len(starts[k]))), (k, used)
        body.append(re.sub(r"@(\d+)@", lambda g: f"{max(0.0, starts[k][int(g.group(1))] - 0.25):.2f}", sc))
    css = rb.CSS.replace("FONT", rb.T["en"]["font"]) + EXTRA_CSS
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Early race weekly report</title>'
            f'<style>{css}</style></head><body>' + "".join(body)
            + f'<div id="nav"></div><script>{rb.JS % durations}</script></body></html>')


def main() -> int:
    from piper import PiperVoice, SynthesisConfig

    voice_path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(voice_path)
    assert len(scenes()) == len(NARRATION)
    rate, track, durations, starts_all, clock = None, [], [], [], 0.0
    for k, segments in enumerate(NARRATION):
        starts, t = [], LEAD
        for i, text in enumerate(segments):
            tmp = out / f"seg_{k}_{i}.wav"
            with wave.open(str(tmp), "wb") as w:
                voice.synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=1.1))
            with wave.open(str(tmp)) as w:
                rate = w.getframerate()
                audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            tmp.unlink()
            starts.append(t)
            track.append((clock + t, audio))
            t += len(audio) / rate + GAP
        length = round(t - GAP + TAIL, 2)
        durations.append(length)
        starts_all.append(starts)
        clock += length
    total = np.zeros(int(clock * rate) + rate, dtype=np.int16)
    for at, audio in track:
        i = int(at * rate)
        total[i:i + len(audio)] = audio
    with wave.open(str(out / "narration.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(total[:int(clock * rate)].tobytes())
    (out / "v06_en_narrated.html").write_text(build(durations, starts_all), encoding="utf-8")
    (out / "narration.txt").write_text("\n\n".join(f"[{k}] " + "\n".join(s) for k, s in enumerate(NARRATION)) + "\n",
                                       encoding="utf-8")
    words = sum(len(s.split()) for seg in NARRATION for s in seg)
    print("scene lengths", durations, "total", round(clock, 1), "s;", words, "words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
