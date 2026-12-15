"""Story version of the 15 December 2026 weekly-report video: the search for the reason behind phenomenon 2.

Fewer numbers, animated races, and a reminder of the phenomenon first. Reuses the stage and player of
``relay_video_build.py`` and the local Piper voice. Elements carry ``data-at="@i@"`` or ``"@i+s@"``: they appear with
narration segment ``i`` of their scene, ``s`` seconds after it starts. Race bars carry ``data-a0`` / ``data-a1`` (same
placeholders) and grow between those times. Numbers come from the notes listed in ``v06_video.py``.

Usage: ``python scripts/video/v06_video_story.py VOICE.onnx OUT_DIR`` writes ``v06_story.html``, ``narration.wav`` and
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

LEAD, GAP, TAIL = 0.7, 0.5, 1.8

EXTRA_CSS = """
.rrow{display:grid;grid-template-columns:430px 760px 1fr;gap:28px;align-items:center;margin:34px 0}
.rlab{font-size:28px;font-weight:600;line-height:1.3}
.lnr{display:grid;grid-template-columns:120px 1fr;gap:14px;align-items:center;margin:7px 0}
.ln{font-size:22px;font-weight:700}
.ln.o{color:var(--bad)} .ln.b{color:var(--good)}
.lane{height:30px;background:var(--track);border-radius:12px;position:relative;overflow:hidden;border-right:5px solid var(--ink)}
.rf{position:absolute;left:0;top:0;bottom:0;width:0;border-radius:12px}
.rf.o{background:var(--bad)} .rf.b{background:var(--good)}
.outc{font-size:28px;font-weight:700;line-height:1.3}
.outc.o{color:var(--bad)} .outc.b{color:var(--good)}
.outc small{display:block;font-size:22px;font-weight:500;color:var(--ink2)}
.finish{font-size:22px;color:var(--ink2);margin:0 0 0 578px}
.hstrip{display:flex;gap:8px;margin:14px 0 6px}
.hb{width:58px;height:78px;border-radius:9px;background:#fff;border:1.5px solid var(--line);display:flex;flex-direction:column;
    justify-content:space-between;align-items:center;font-size:27px;font-weight:600;overflow:hidden}
.hb span{padding-top:8px}
.hb i{display:block;width:100%;height:20px;background:#f6b48f}
.hb.bos{background:#191919;color:#fff;font-size:17px}
.big2{font-size:46px;line-height:1.3;font-weight:700;max-width:1600px}
.pill2{display:inline-block;background:#fff;border:2px solid var(--ink);border-radius:14px;padding:18px 28px;font-size:30px;line-height:1.4}
.mark{font-weight:800;font-size:34px;margin-right:10px}
.okc{color:var(--good)} .noc{color:var(--bad)}
.twoc{display:flex;gap:40px;margin-top:30px}
.twoc .card{flex:1}
.twoc .card p{font-size:28px}
"""

ANIM_JS = """
const _base = window.setTime;
window.setTime = function (t) {
  let sig = _base(t);
  let k = DUR.length - 1; for (let i = 0; i < DUR.length; i++) if (t < START[i] + DUR[i]) { k = i; break; }
  const local = t - START[k];
  scenes[k].querySelectorAll('[data-a0]').forEach(e => {
    const a0 = parseFloat(e.dataset.a0), a1 = parseFloat(e.dataset.a1);
    const g = clamp((local - a0) / (a1 - a0)); const eased = 1 - Math.pow(1 - g, 2);
    e.style.width = (parseFloat(e.dataset.w) * eased).toFixed(2) + '%'; sig += ',' + eased.toFixed(3);
  });
  return sig;
};
setTime(parseFloat(new URLSearchParams(location.search).get('t') || '0'));
"""


def race(label: str, w0: int, w1: int, seg: int, outcome: str, cls: str, start: float = 0.4, length: float = 2.6,
         note: str = "") -> str:
    a0, a1 = f"@{seg}+{start}@", f"@{seg}+{start + length}@"
    lane = lambda c, w, name: (f'<div class="lnr"><span class="ln {c}">{name}</span><div class="lane">'
                               f'<div class="rf {c}" data-w="{w}" data-a0="{a0}" data-a1="{a1}"></div></div></div>')
    small = f"<small>{note}</small>" if note else ""
    return (f'<div class="rrow" data-at="@{seg}@"><div class="rlab">{label}</div><div>{lane("o", w0, "Layer 0")}'
            f'{lane("b", w1, "Layer 1")}</div><div class="outc {cls}" data-at="@{seg}+{start + length}@">{outcome}{small}</div></div>')


def handle_strip(bos: bool = False) -> str:
    toks = list("qhxABCDmwABC")
    cells = ['<div class="hb bos"><span>start</span><i style="background:transparent"></i></div>'] if bos else []
    cells += [f'<div class="hb"><span>{c}</span><i></i></div>' for c in toks]
    return '<div class="hstrip">' + "".join(cells) + "</div>"


def scenes() -> list[str]:
    card = rb.card
    s = []
    s.append('<section class="scene title"><h1>Looking for the <i>why</i><br>behind phenomenon 2</h1>'
             '<p class="sub" data-at="@0@">A guess, two tests, one surprise, and two ideas that failed</p>'
             '<p class="foot" data-at="@1@">Weekly report · 15 December 2026 · about 3 minutes</p></section>')
    # 1 reminder
    good = f'{rb.arcs("good")}<p>Finds the earlier copy <b>by content</b> and copies what came next. Always right.</p>'
    bad = f'{rb.arcs("bad")}<p><b>Counts positions</b>: looks a fixed distance back. Right only part of the time.</p>'
    s.append('<section class="scene"><h1>1 · A reminder: the phenomenon</h1>'
             f'<div data-at="@0@">{rb.strip()}<p class="cap">Random tokens; one segment repeats. '
             'To continue it, the model must find the earlier copy.</p></div>'
             f'<div class="cols" style="margin-top:22px"><div class="col">{card("The textbook way", "#257de0", good, "@1@")}</div>'
             f'<div class="col">{card("The shortcut", "#f47230", bad, "@2@")}</div></div>'
             '<div class="bottom" style="bottom:96px"><span class="pill" data-at="@3@">With a modern training recipe, '
             'almost every run takes the shortcut. Last time we found the trigger: layer 0\'s <b>direct path</b>. '
             'Switch it off early, and most runs find the textbook way.</span></div></section>')
    # 2 question
    flow = ('<div class="flow"><div class="bx">input tokens</div><div class="ar">↓</div>'
            '<div class="bx l">Layer 0</div><div class="ar">↓</div>'
            '<div style="display:flex;gap:18px;justify-content:center">'
            '<div class="bx" style="width:300px;font-size:24px;border-color:var(--bad);background:#fdeee6"><b>direct path</b><br>'
            'straight to the answer</div><div class="bx l" style="width:300px;font-size:24px">through Layer 1</div></div>'
            '<div class="ar">↓</div><div class="bx">prediction</div></div>')
    s.append('<section class="scene"><h1>2 · This week\'s question: <i>why</i>?</h1>'
             f'<div class="cols" style="margin-top:50px"><div class="col" style="flex:0 0 700px" data-at="@1@">{flow}</div>'
             '<div class="col"><p class="big2" data-at="@0@">We knew <span style="color:var(--bad)">what</span> '
             'triggers the shortcut.<br>But <span style="color:var(--good)">why</span> does a shortcut grow from it?</p>'
             '<p data-at="@2@" style="margin-top:50px;font-size:32px;color:var(--ink2)">Goal: a rule that predicts new cases '
             '<b style="color:var(--ink)">before</b> we run them.</p></div></div></section>')
    # 3 the guess
    s.append('<section class="scene"><h1>3 · Our guess: an early race</h1>'
             '<p class="lead" data-at="@0@">Early in training, both layers can grab the same easy trick: '
             '<b>look a fixed distance back</b>.</p>'
             '<p class="finish" data-at="@0@">finish line: the trick is grabbed →</p>'
             + race("Layer 0 grabs it first", 100, 55, 1, "→ shortcut", "o")
             + race("Layer 1 grabs it first", 50, 100, 1, "→ textbook way", "b", start=3.2)
             + '<div class="twoc">'
             + card("Layer 0 needs 1 · a handle", "#f47230",
                    f'{handle_strip()}<p style="font-size:25px">a part of its input that is the same at every position, '
                    'so it can grab a position without reading the content</p>', "@2@")
             + card("Layer 0 needs 2 · the direct path", "#f47230",
                    '<p style="font-size:26px;margin-top:6px">which turns that grip into a quick gain, '
                    'so layer 0 gets there first</p>', "@3@")
             + '</div></section>')
    # 4 test 1
    s.append('<section class="scene"><h1>4 · Test 1: take the handle away, then give it back</h1>'
             '<p class="lead" data-at="@0@" style="font-size:28px;margin-top:16px">RoPE models (the position scheme of '
             'today\'s large models) leave layer 0 almost no handle.</p>'
             + race("RoPE, no handle", 45, 100, 0, "→ textbook way", "b", start=2.0, note="18 of 24 runs")
             + race("+ a handle, added by hand", 100, 50, 1, "→ shortcut", "o", note="textbook: 1 of 24")
             + race("+ handle, direct path off", 30, 100, 2, "→ textbook way", "b", note="23 of 24 runs")
             + '<div class="bottom" style="bottom:96px"><span class="pill2" data-at="@3@"><span class="mark okc">✓</span>'
             'Predicted before running: a <b>smaller handle</b> can be made up for by a <b>stronger direct path</b>, '
             'and the other way round. Both came true.</span></div></section>')
    # 5 test 2
    grow = ('<div data-at="@2@" style="margin-top:30px"><h4 style="font-size:26px;margin-bottom:6px">Shared part of layer 0\'s '
            'input, growing over the first 800 training steps</h4>'
            '<div class="lnr" style="grid-template-columns:300px 700px 120px"><span class="ln o">with start token</span>'
            '<div class="lane" style="border-right:none"><div class="rf o" data-w="88" data-a0="@2+0.5@" data-a1="@2+4.5@">'
            '</div></div><span class="ln o" data-at="@2+4.5@">35%</span></div>'
            '<div class="lnr" style="grid-template-columns:300px 700px 120px"><span class="ln b">without</span>'
            '<div class="lane" style="border-right:none"><div class="rf b" data-w="18" data-a0="@2+0.5@" data-a1="@2+4.5@">'
            '</div></div><span class="ln b" data-at="@2+4.5@">7%</span></div></div>')
    s.append('<section class="scene"><h1>5 · Test 2: a start token, and a surprise</h1>'
             f'<div data-at="@0@" style="margin-top:20px">{handle_strip(bos=True).replace("<i></i>", "<i style=\'background:transparent\'></i>")}'
             '<p class="cap">Real language models put a special start token in front of every text. We added one.</p></div>'
             + race("with a start token", 100, 50, 1, "→ shortcut", "o", note="textbook: 2 of 24")
             + grow
             + '<div class="bottom" style="bottom:96px"><span class="pill2" data-at="@3@"><span class="mark noc">!</span>'
             'The model <b>built its own handle</b>. I had predicted the opposite.</span></div></section>')
    # 6 what failed
    s.append('<section class="scene"><h1>6 · What did not work</h1>'
             '<p class="lead" data-at="@0@">Two stronger ideas failed. Both are reported in the paper.</p><div class="twoc">'
             + card("✗ A small equation for the race", "#f47230",
                    "<p>Meant to predict outcomes as numbers. It could not even reproduce our past results.</p>", "@1@")
             + card("✗ “The direction of the early push decides”", "#f47230",
                    "<p>Not supported by the data, and our test for it had a design flaw.</p>", "@2@")
             + '</div><div class="bottom" style="bottom:110px"><span class="pill2" data-at="@3@"><span class="mark okc">✓</span>'
             'One thing held everywhere: switching off the direct path <b>never</b> made the textbook way rarer.'
             '</span></div></section>')
    # 7 learned and next
    s.append('<section class="scene"><h1>7 · What we learned, and what is next</h1>'
             '<div data-at="@0@" style="margin-top:40px"><span class="pill" style="font-size:34px">The shortcut wins when layer 0 '
             'has a handle and a direct path, and gets to the trick first.</span></div>'
             '<p data-at="@1@" style="margin-top:40px;font-size:30px"><span class="mark okc">✓</span>A rule in words: it '
             'predicted two new results and explains the start-token surprise.</p>'
             '<p data-at="@1+3@" style="margin-top:14px;font-size:30px"><span class="mark noc">✗</span>Not a rule in numbers: '
             'it cannot predict exact outcomes.</p>'
             '<div class="bottom" style="bottom:96px"><span class="pill2" data-at="@2@"><b>Next:</b> stop the mechanism '
             'hunt here and write a short journal paper (TMLR). Your view on the journal and the title would help.'
             '</span></div></section>')
    return s


NARRATION = [
    ["This is my weekly report on phenomenon two. This time, I want to show the reasoning, more than the numbers.",
     "We knew what happens. This week, I tried to find out why."],
    ["First, a reminder. The model sees random tokens, and somewhere, a segment repeats. To continue it, the model "
     "must find the earlier copy.",
     "There are two ways to do this. The textbook way looks for the same token earlier, by its content, and copies what "
     "came next. It is always right.",
     "The shortcut just counts positions. It looks a fixed distance back, which is right only part of the time.",
     "With a modern training recipe, almost every run falls into the shortcut. Last time, we found the trigger. Early "
     "in training, layer zero sends its output straight to the answer. We call this the direct path. Switch it off "
     "early, and most runs find the textbook way."],
    ["But knowing the trigger is not the same as knowing the reason.",
     "Layer zero's output can reach the prediction directly, or go through layer one. The direct route is the "
     "trigger. But why should a shortcut grow from it?",
     "If we understood the reason, we could predict new cases before running them. That was the goal of this week."],
    ["Our guess is a race. Early in training, both layers can grab the same easy trick: looking a fixed distance back.",
     "Whoever grabs it first, wins, and the other layer adapts around it. If layer zero is first, we get the "
     "shortcut. If layer one is first, the textbook way forms.",
     "But layer zero can only win with two things. First, a handle: a part of its input that is the same at every "
     "position, so it can grab a position without reading the content.",
     "Second, the direct path, which turns that grip into a quick gain, so layer zero gets there first."],
    ["To test this, we used rope models. Rope is the position scheme of today's large models, and it leaves layer "
     "zero almost no handle. As the guess predicts, layer one wins, and most runs find the textbook way.",
     "Then we gave layer zero a handle, by hand. Now layer zero wins the race, and almost every run takes the shortcut.",
     "Keep the handle, but switch off the direct path, and layer one wins again.",
     "We also wrote down a prediction before running: a smaller handle can be made up for by a stronger direct path, "
     "and the other way round. Both came true."],
    ["Next, something real language models already have: a special start token at the front of every text. We added "
     "one, and expected little to change.",
     "Instead, layer zero won the race again. Only two of twenty-four runs found the textbook way.",
     "Looking inside, we saw why. During training, the token vectors grew a shared part, the same in every input. "
     "With the start token it grows to thirty-five percent of layer zero's input. Without it, seven.",
     "So the model built its own handle. I had predicted the opposite, and this was the most interesting surprise of "
     "the week."],
    ["Two stronger ideas did not work, and both will be in the paper.",
     "First, I tried to write the race as a small equation, to predict outcomes as numbers. It could not even "
     "reproduce our past results.",
     "Second, the idea that the direction of the early push decides the outcome. The data did not support it, and our "
     "test for it also had a design flaw.",
     "But one thing held in every case: switching off the direct path never made the textbook way rarer."],
    ["So, what did we learn? The shortcut wins when layer zero has a handle and a direct path, and gets to the trick "
     "first.",
     "It is a rule in words. It predicted two new results, and it explains the start-token surprise. But it is not a "
     "rule in numbers.",
     "Next, I will stop the mechanism hunt here, and write it up as a short journal paper, for T M L R. Your view on "
     "the journal and the title would help me a lot."],
]


def fill(sc: str, starts: list[float]) -> str:
    def rep(g: re.Match) -> str:
        i, off = int(g.group(1)), float(g.group(2) or 0.0)
        return f"{max(0.0, starts[i] - 0.25 + off):.2f}"
    return re.sub(r"@(\d+)(?:\+([0-9.]+))?@", rep, sc)


def build(durations: list[float], starts: list[list[float]]) -> str:
    body = [fill(sc, starts[k]) for k, sc in enumerate(scenes())]
    css = rb.CSS.replace("FONT", rb.T["en"]["font"]) + EXTRA_CSS
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Why the shortcut wins</title>'
            f'<style>{css}</style></head><body>' + "".join(body)
            + f'<div id="nav"></div><script>{rb.JS % durations}</script><script>{ANIM_JS}</script></body></html>')


def main() -> int:
    from piper import PiperVoice, SynthesisConfig

    voice_path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(voice_path)
    assert len(scenes()) == len(NARRATION)
    rate, track, durations, starts_all, clock = None, [], [], [], 0.0
    for k, segments in enumerate(NARRATION):
        used = {int(x) for x in re.findall(r"@(\d+)", scenes()[k])}
        assert used <= set(range(len(segments))), (k, used)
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
            t += max(len(audio) / rate, 3.2 if k in (3, 4, 5) else 0.0) + GAP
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
    (out / "v06_story.html").write_text(build(durations, starts_all), encoding="utf-8")
    (out / "narration.txt").write_text("\n\n".join(f"[{k}] " + "\n".join(s) for k, s in enumerate(NARRATION)) + "\n",
                                       encoding="utf-8")
    words = sum(len(s.split()) for seg in NARRATION for s in seg)
    print("scene lengths", durations, "total", round(clock, 1), "s;", words, "words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
