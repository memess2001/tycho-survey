"""Narrated English version of the relay explainer: synthesise the narration locally, re-time the page to the speech,
and write the page plus one audio track.

The narration is spoken by a local Piper voice (no text leaves the machine). Each scene has a list of spoken segments;
``CUES`` says which segment brings in each group of elements of ``relay_video_build.py`` (in the order of that
script's built-in reveal times).

Usage: ``python scripts/video/relay_video_narrate.py VOICE.onnx OUT_DIR`` writes ``relay_en_narrated.html``,
``narration.wav`` and ``narration.txt``. Then capture frames with ``relay_video_capture.js`` and join with ffmpeg.
"""
from __future__ import annotations

import re
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relay_video_build as rb  # noqa: E402

LEAD, GAP, TAIL = 0.7, 0.5, 1.6                      # seconds: before the first segment, between segments, after the last

NARRATION = [
    ["This is a short report on phenomenon two in my small Transformer experiments: a shortcut that competes with the textbook solution.",
     "I will cover what it is, what we found this week, and how much of it is new."],
    ["First, the task. Each sequence is a row of random tokens, in which one segment appears twice.",
     "Here, the segment A, B, C, D, E comes back later. After the second D, the model should predict E.",
     "So the next token is fully predictable, if the model can find the first copy.",
     "The settings are in the box. We report the loss on the repeated part."],
    ["The model is a two-layer Transformer. One idea is enough here: a layer lets every position look back at earlier positions, and add what it finds to its own running vector.",
     "Each block adds its output to that same vector.",
     "Two layers means two rounds of looking back.",
     "The model is small, and the baseline has attention only. The details are in the box."],
    ["There are two ways to solve the task. The textbook way matches by content. Layer zero records, at every position, which token came just before. "
     "Layer one then finds the place that follows the current token, and copies the answer. The loss is about zero point two.",
     "The other way is a shortcut that counts positions. It looks a fixed number of steps away from the right place, and relays the token. "
     "That is only partly right, and the loss stays near one point one.",
     "The same model, on the same data, ends in one or the other, depending only on the random seed.",
     "So, what decides which one a run falls into?"],
    ["Study one ran on the CPU server: seventy-six configurations, about two thousand runs, and at least twenty-four seeds each, with the decision rule fixed in advance.",
     "The table shows how often a run reached the content-matching circuit.",
     "A higher learning rate pushes runs into the shortcut.",
     "A larger batch helps, but more weakly. One doubling of the learning rate is offset by about three doublings of the batch.",
     "Simple formulas that I had fitted earlier, on three seeds, did not survive."],
    ["Next, modern design. Real models add a second block in every layer, the M L P, and train with Adam W and a warm-up.",
     "We tried three such settings.",
     "None of the seventy-two runs found the textbook circuit.",
     "The shortcut became the only outcome."],
    ["The fix is simple. During training, we multiply what layer zero writes into the running vector by a constant: one half, or one quarter.",
     "Afterwards, it is folded into the weights, so the final model is an ordinary Transformer.",
     "With Adam, this equals a smaller starting value, and a smaller learning rate, for that output matrix.",
     "Without scaling: zero of twenty-four. Scaling only the attention block rescues about half. Scaling only the M L P block does nothing. Scaling both gives twenty-three of twenty-four.",
     "It also holds in the other two settings, including a wider model, run as a blind test.",
     "This was a second study on new seeds, with predictions written down in advance.",
     "In total: from zero of seventy-two, to ninety-one of ninety-six."],
    ["Where does the trap end? Large models today use a position scheme called rope, where positions act as rotations inside attention.",
     "With rope and two layers, the trap mostly disappears without any fix.",
     "With the M L P and a higher learning rate, some runs still fall in, and scaling still helps.",
     "With four layers, rope solves every run. With absolute positions, fourteen of twenty-four succeed, and scaling does not help.",
     "Twice the training time gives seventeen. Six runs stay in the shortcut.",
     "So rope removes most of the trap, and the fix stops at four layers.",
     "It is a phenomenon of small models with absolute positions, and we know where it stops."],
    ["How new is this? The fourteen closest papers were read in full this week. Most of the framework is known: the two outcomes; the race between sub-circuits; "
     "the split by random seed; the assembly in stages; and that smaller initial weights favour the generalising solution.",
     "Three things were not found. First, scaling only layer zero flips the outcome, and the two blocks are not interchangeable. Second, the boundary with rope and depth. "
     "Third, the learning rate matters more than the batch size. And the evidence is strong: two studies with predictions fixed in advance, and about three thousand runs.",
     "In one sentence: the framework is known. Our part is one concrete knob, and its range of validity."],
    ["The limits are clear. One synthetic task, small models, and no explanation yet of why the fix works. Three published results point the other way. "
     "And the papers were read by an A I assistant; my own reading is in progress.",
     "The deciding control is to shrink the initial weights of the whole model, as Zhang and co-authors did. If that works equally well, our result is a special case of theirs. "
     "Then, a short workshop paper, and a journal version only if the controls go our way.",
     "To summarise: a real effect, a clear boundary, and a narrow, but concrete, claim to novelty."],
]
# for each scene: the narration segment that brings in each built-in reveal time, in increasing order of those times
CUES = [[1, 1], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 5, 6],
        [0, 0, 1, 2], [0, 1, 2]]


def main() -> int:
    from piper import PiperVoice, SynthesisConfig

    voice_path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(voice_path)
    plain = rb.build("en")
    scenes = re.findall(r'<section class="scene.*?</section>', plain, flags=re.S)
    assert len(scenes) == len(NARRATION) == len(CUES)
    rate, track, durations, remaps, clock = None, [], [], [], 0.0
    for k, (segments, cue) in enumerate(zip(NARRATION, CUES)):
        old = sorted({float(x) for x in re.findall(r'data-at="([0-9.]+)"', scenes[k])})
        assert len(old) == len(cue), (k, old, cue)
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
        remaps.append({a: max(0.0, starts[c] - 0.25) for a, c in zip(old, cue)})
        durations.append(length)
        clock += length
    total = np.zeros(int(clock * rate) + rate, dtype=np.int16)
    for at, audio in track:
        i = int(at * rate)
        total[i:i + len(audio)] = audio
    with wave.open(str(out / "narration.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(total[:int(clock * rate)].tobytes())
    (out / "relay_en_narrated.html").write_text(rb.build("en", durations, remaps), encoding="utf-8")
    (out / "narration.txt").write_text("\n\n".join(f"[{k}] " + "\n".join(s) for k, s in enumerate(NARRATION)) + "\n", encoding="utf-8")
    words = sum(len(s.split()) for seg in NARRATION for s in seg)
    print("scene lengths", durations, "total", round(clock, 1), "s;", words, "words")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
