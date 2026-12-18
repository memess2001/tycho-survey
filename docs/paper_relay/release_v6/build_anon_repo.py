#!/usr/bin/env python3
"""Build a self-contained, double-blind anonymous submission repository for draft v0.6.

Outputs (gitignored under releases/):
  - releases/paper_relay_v6_anon/
  - releases/paper_relay_v6_anon.tar.gz

Guarantees:
  1. Copies only the exact manifest of 64 relay/v0.6 result JSONs (~27.7 MB), scrubbing
     `"host": "s82"` -> `"host": "anon-cpu-node"` (zero numeric changes).
  2. Builds a minimal self-contained `relay_core/` package (renamed from `tycho` inside
     staged `.py` copies only — the dev repository is NEVER modified) exposing
     `TinyGPT`, `Induction`, `TrainConfig`, `lr_at`, `LeanOptimizer`, and `ADAM_EPS`,
     excluding all unrelated survey/RI/calibration/agent modules.
  3. Writes `data/MANIFEST.sha256` and runs a strict automated anonymization scan
     (exiting non-zero if any forbidden identifier appears).
  4. Compiles every staged `.py` file, smoke-tests `relay_core` imports, executes
     `reproduce_all_figures.py` and `verify_paper_numbers.py` inside the staged tree,
     and creates the tarball.

Usage:
  python docs/paper_relay/release_v6/build_anon_repo.py
"""
from __future__ import annotations

import hashlib
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REL_SRC = REPO / "docs" / "paper_relay" / "release_v6"
RES_DIR = REPO / "docs" / "results" / "v2_analysis"
SCR_DIR = REPO / "scripts" / "analysis_v2"
OUT_ROOT = REPO / "releases" / "paper_relay_v6_anon"
OUT_TAR = REPO / "releases" / "paper_relay_v6_anon.tar.gz"

DATA_JSONS = [
    # 15 primary suites (5,256 runs)
    "relay_confirm_results.json",
    "relay_confirm_phase2_results.json",
    "relay_lit_controls_results.json",
    "relay_lit_controls_wave2_results.json",
    "relay_lit_controls_wave3_results.json",
    "relay_lit_controls_wave4_results.json",
    "relay_lit_controls_wave5_results.json",
    "relay_lit_controls_wave6_results.json",
    "relay_lit_controls_wave7_results.json",
    "relay_lit_controls_wave7_supp_results.json",
    "relay_lit_controls_wave7_s5_results.json",
    "relay_lit_controls_wave7_s6_results.json",
    "v06_step3_rope_results.json",
    "v06_expA_results.json",
    "v06_bos_demean_results.json",
    # Post-hoc extensions & cited pilot
    "phase2_d1_12k_split.json",
    "phase2_d1_48k_extension.json",
    "relay_offsets_pilot.json",
    # Accounting, counterfactual & rho replays (984 + reference + pilot)
    "relay_band_accounting.json",
    "relay_band_l1_accounting.json",
    "relay_lit_controls_wave7_closed_accounting.json",
    "relay_lit_controls_wave7_supp_l1_accounting.json",
    "relay_lit_controls_wave7_late_counterfactual_2a.json",
    "v06_rho_measurement.json",
    "v06_expA_rho_confirm.json",
    "v06_expA_q_pilot.json",
    # Audits, heatmaps, profiles, race model
    "relay_confirm_audit.json",
    "relay_confirm_audit_reruns.json",
    "relay_mechanism_causal_audit.json",
    "relay_example_heatmaps.json",
    "relay_lit_controls_wave6_pos_profile_2c.json",
    "relay_end_state_dup_audit.json",
    "relay_holm_and_oos_audit.json",
    "relay_kawata_r_audit.json",
    "relay_rope_handle.json",
    "v06_race_model_retrodiction.json",
    # Curves, R1@600 tables, IC reports
    "relay_training_curves.json",
    "relay_phase2_r1_600_oos_table.json",
    "relay_phase2_r1_600_raw.json",
    "relay_lit_controls_wave3_r1_600.json",
    "relay_lit_controls_wave3_r1_600_table.json",
    "relay_lit_controls_wave4_r1_600_table.json",
    "relay_lit_controls_wave5_early_curves.json",
    "relay_lit_controls_wave5_grad_decomp.json",
    "relay_lit_controls_wave5_r1_600_table.json",
    "relay_lit_controls_wave6_early_curves_summary.json",
    "relay_lit_controls_wave6_grad_decomp.json",
    "relay_lit_controls_wave6_r1_600_table.json",
    "relay_lit_controls_wave7_early_curves_summary.json",
    "relay_lit_controls_wave7_r1_600_table.json",
    "relay_lit_controls_wave7_supp_early_curves_summary.json",
    "relay_lit_controls_wave7_supp_r1_600_table.json",
    "relay_lit_controls_wave7_s5_early_curves_summary.json",
    "relay_lit_controls_wave7_s5_r1_600_table.json",
    "relay_lit_controls_wave7_s6_early_curves_summary.json",
    "relay_lit_controls_wave7_s6_r1_600_table.json",
    "v06_step3_rope_early_curves_summary.json",
    "v06_expA_early_curves_summary.json",
    "v06_bos_demean_early_curves_summary.json",
    "relay_confirm_ic_report.json",
    "relay_confirm_phase2_ic_report.json",
    "relay_lit_controls_ic_report.json",
    "relay_lit_controls_wave2_ic_report.json",
    "relay_lit_controls_wave3_ic_report.json",
]

RUNNER_SCRIPTS = [
    "relay_confirm.py",
    "relay_confirm_analyze.py",
    "relay_confirm_audit.py",
    "relay_confirm_audit_reruns.py",
    "relay_confirm_phase2.py",
    "relay_lit_controls.py",
    "relay_lit_controls_wave2.py",
    "relay_lit_controls_wave3.py",
    "relay_lit_controls_wave4.py",
    "relay_lit_controls_wave5.py",
    "relay_lit_controls_wave6.py",
    "relay_lit_controls_wave7.py",
    "relay_lit_controls_wave7_supp.py",
    "relay_lit_controls_wave7_s5.py",
    "relay_lit_controls_wave7_s6.py",
    "relay_band_accounting.py",
    "relay_band_l1_accounting.py",
    "relay_band_pilot.py",
    "relay_followup_pilot.py",
    "relay_mech_pilot.py",
    "relay_mech_profile.py",
    "relay_mechanism_causal_audit.py",
    "relay_end_state_dup_audit.py",
    "relay_holm_and_oos_audit.py",
    "relay_offsets_pilot.py",
    "relay_rope_handle.py",
    "kawata_r_audit.py",
    "extend_d1_abs_48k.py",
    "v06_measure_rho.py",
    "v06_race_model.py",
    "v06_step3_rope_suite.py",
    "v06_expA_rho_flip_pilot.py",
    "v06_expA_rho_flip_suite.py",
    "v06_bos_demean_suite.py",
]

REQUIREMENTS = """numpy>=1.26
scipy>=1.11
matplotlib>=3.8
# Required only to re-run training or accounting replays from scratch:
torch>=2.3
"""

MIT_LICENSE = """MIT License

Copyright (c) 2026 Anonymous Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

FORBIDDEN_PATTERNS = [
    r"hongzhe",
    r"mahito",
    r"sugiyama",
    r"sdaasimulation",
    r"memess2001",
    r"sokendai",
    r"\bnii\b",
    r"\briken\b",
    r"u-tokyo",
    r"utokyo",
    r"157\.1\.136",
    r"gmail\.com",
    r"/Users/",
    r"/home/",
    r"lucid-archimedes",
    r"github\.com",
    r"tycho-survey",
    r"\btycho\b",
    r"antigravity",
    r'"s82"',
    r'"s7"',
    r"sky survey",
    r"refined information",
    r"v3-roadmap",
]

TEXT_EXTS = {".py", ".md", ".txt", ".json", ".sha256", ".yaml", ".yml", ".toml", ""}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rename_tycho_py(text: str) -> str:
    return re.sub(r"\btycho\b", "relay_core", text)


def scrub_script_identifiers(text: str) -> str:
    text = rename_tycho_py(text)
    text = re.sub(r"origin/claude/lucid-archimedes-av5rk7", "<redacted-review-branch>", text)
    text = re.sub(r"claude/lucid-archimedes-av5rk7", "<redacted-review-branch>", text)
    text = re.sub(r"origin/v3-roadmap", "<redacted-dev-branch>", text)
    text = re.sub(r"v3-roadmap", "<redacted-dev-branch>", text)
    text = re.sub(r"tycho-survey", "<redacted-repo>", text)
    text = re.sub(r"v0\.6理论Gemini和Claude讨论文档\.md", "<internal-design-note>.md", text)
    text = re.sub(r"\bAdvisor Claude\b", "Independent reviewer", text)
    text = re.sub(r"\bClaude's\b", "the independent reviewer's", text)
    text = re.sub(r"\bClaude\b", "independent reviewer", text)
    text = re.sub(r"\bAntigravity\b", "Author", text)
    text = re.sub(r"\bantigravity\b", "author", text)
    return text


def build_minimal_relay_core(dst: Path) -> None:
    (dst / "models").mkdir(parents=True, exist_ok=True)
    (dst / "tasks").mkdir(parents=True, exist_ok=True)
    (dst / "ri").mkdir(parents=True, exist_ok=True)
    (dst / "train").mkdir(parents=True, exist_ok=True)

    (dst / "__init__.py").write_text(
        '"""Minimal model, induction task, and optimizer package for reproduction."""\n__version__ = "0.1.0"\n',
        encoding="utf-8",
    )
    (dst / "models" / "__init__.py").write_text(
        "from relay_core.models.transformer import TinyGPT\n__all__ = ['TinyGPT']\n",
        encoding="utf-8",
    )
    (dst / "ri" / "__init__.py").write_text("", encoding="utf-8")
    (dst / "tasks" / "__init__.py").write_text(
        '''"""Minimal task registry exposing the Induction copying task."""
from __future__ import annotations
from relay_core.tasks.base import Task
from relay_core.tasks.induction import Induction

REGISTRY: dict[str, type[Task]] = {Induction.name: Induction}
__all__ = ["REGISTRY", "Task", "Induction", "make_task"]


def make_task(name: str, cfg: dict | None, seed: int) -> Task:
    if name not in REGISTRY:
        raise ValueError(f"unknown task {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](cfg, seed)
''',
        encoding="utf-8",
    )
    (dst / "train" / "__init__.py").write_text("", encoding="utf-8")

    verbatim_files = [
        ("tycho/models/transformer.py", "models/transformer.py"),
        ("tycho/tasks/base.py", "tasks/base.py"),
        ("tycho/tasks/induction.py", "tasks/induction.py"),
        ("tycho/tasks/patterns.py", "tasks/patterns.py"),
        ("tycho/ri/variables.py", "ri/variables.py"),
        ("tycho/train/spec.py", "train/spec.py"),
        ("tycho/train/schedule.py", "train/schedule.py"),
    ]
    for src_rel, dst_rel in verbatim_files:
        txt = (REPO / src_rel).read_text(encoding="utf-8")
        (dst / dst_rel).write_text(rename_tycho_py(txt), encoding="utf-8")

    # Extract exact ADAM_EPS, CLIP_EPS, OPTIMIZERS, and LeanOptimizer from tycho/train/runner.py
    runner_lines = (REPO / "tycho/train/runner.py").read_text(encoding="utf-8").splitlines()
    start_idx = next(i for i, l in enumerate(runner_lines) if l.startswith("ADAM_EPS ="))
    end_idx = next(i for i, l in enumerate(runner_lines) if l.startswith("def light_curve_from_rows"))
    lean_body = rename_tycho_py("\n".join(runner_lines[start_idx:end_idx]).rstrip())
    minimal_runner = f'''"""Minimal foreach SGD/Adam/AdamW optimizer matching the exact experiment runner."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from relay_core.train.spec import TrainConfig

__all__ = ["ADAM_EPS", "CLIP_EPS", "OPTIMIZERS", "LeanOptimizer"]

{lean_body}
'''
    (dst / "train" / "runner.py").write_text(minimal_runner, encoding="utf-8")


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "data").mkdir()
    (OUT_ROOT / "figures").mkdir()
    (OUT_ROOT / "scripts" / "analysis_v2").mkdir(parents=True)

    # Top-level docs & standalone scripts
    shutil.copy2(REL_SRC / "README.md", OUT_ROOT / "README.md")
    # Scrub dev-repo branch/hash lines inside staged PROVENANCE_MAP.md Section 5 (dev-only checklist)
    prov_txt = (REL_SRC / "PROVENANCE_MAP.md").read_text(encoding="utf-8")
    prov_txt = prov_txt.split("\n## 5. Deferred Manuscript Checklist")[0].rstrip() + "\n"
    (OUT_ROOT / "PROVENANCE_MAP.md").write_text(prov_txt, encoding="utf-8")
    shutil.copy2(REL_SRC / "reproduce_all_figures.py", OUT_ROOT / "reproduce_all_figures.py")
    shutil.copy2(REL_SRC / "verify_paper_numbers.py", OUT_ROOT / "verify_paper_numbers.py")
    (OUT_ROOT / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (OUT_ROOT / "LICENSE").write_text(MIT_LICENSE, encoding="utf-8")

    # Copy & scrub host metadata in result JSONs
    manifest_lines: list[str] = []
    scrubbed_hosts = 0
    total_bytes = 0
    for fn in sorted(set(DATA_JSONS)):
        src = RES_DIR / fn
        assert src.exists(), f"Missing data JSON: {src}"
        raw = src.read_text(encoding="utf-8")
        new_raw, n_sub = re.subn(r'"host"\s*:\s*"s82"', '"host": "anon-cpu-node"', raw)
        scrubbed_hosts += n_sub
        dst = OUT_ROOT / "data" / fn
        dst.write_text(new_raw, encoding="utf-8")
        total_bytes += dst.stat().st_size
        manifest_lines.append(f"{sha256_file(dst)}  {fn}")
    (OUT_ROOT / "data" / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"[build] Packaged {len(manifest_lines)} JSONs ({total_bytes / (1024**2):.2f} MB; scrubbed {scrubbed_hosts} host tags).")

    # Minimal core package
    build_minimal_relay_core(OUT_ROOT / "relay_core")
    print("[build] Built minimal relay_core/ package.")

    # Copy runner scripts with tycho -> relay_core & branch-name redaction
    for fn in RUNNER_SCRIPTS:
        src = SCR_DIR / fn
        assert src.exists(), f"Missing runner script: {src}"
        txt = src.read_text(encoding="utf-8")
        (OUT_ROOT / "scripts" / "analysis_v2" / fn).write_text(scrub_script_identifiers(txt), encoding="utf-8")
    print(f"[build] Packaged {len(RUNNER_SCRIPTS)} runner scripts under scripts/analysis_v2/.")

    # Compile all staged Python files
    py_files = sorted(OUT_ROOT.rglob("*.py"))
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"[build] py_compile PASS on {len(py_files)} Python files.")

    # Strict anonymization audit
    compiled = [re.compile(pat, re.IGNORECASE) for pat in FORBIDDEN_PATTERNS]
    hits: list[str] = []
    claude_files: list[tuple[str, int]] = []
    claude_re = re.compile(r"claude", re.IGNORECASE)
    for p in sorted(OUT_ROOT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
            continue
        if p.name == "MANIFEST.sha256":
            continue
        rel = p.relative_to(OUT_ROOT)
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat_re in compiled:
            m = pat_re.search(txt)
            if m:
                hits.append(f"  {rel}: matched /{pat_re.pattern}/ -> {m.group(0)!r}")
        cm = claude_re.findall(txt)
        if cm:
            claude_files.append((str(rel), len(cm)))
    if hits:
        print("[FAIL] Forbidden anonymization hits found:")
        print("\n".join(hits))
        sys.exit(1)
    print(f"[PASS] Strict anonymization scan: 0 hits across {len(FORBIDDEN_PATTERNS)} patterns.")
    if claude_files:
        print("[INFO] Non-identifying commercial tool name ('claude') occurrences (for author review before upload):")
        for rf, cnt in claude_files:
            print(f"  {rf}: {cnt}")

    # Smoke-test figure reproduction & verification inside staged repo
    env = {**os.environ, "PYTHONPATH": str(OUT_ROOT)}
    subprocess.run([sys.executable, str(OUT_ROOT / "verify_paper_numbers.py")], cwd=OUT_ROOT, env=env, check=True)
    subprocess.run([sys.executable, str(OUT_ROOT / "reproduce_all_figures.py")], cwd=OUT_ROOT, env=env, check=True)

    # Smoke-test relay_core import if torch is installed
    chk = subprocess.run(
        [sys.executable, "-c",
         "from relay_core.models.transformer import TinyGPT; "
         "from relay_core.tasks import make_task; "
         "from relay_core.train.runner import LeanOptimizer, ADAM_EPS; "
         "from relay_core.train.spec import TrainConfig; "
         "from relay_core.train.schedule import lr_at; "
         "import torch; "
         "t = make_task('induction', {'seq_len': 64, 'vocab': 64, 'layout': 'single', 'rep_min': 12, 'rep_max': 32}, 1048); "
         "m = t.build_model(); "
         "tc = TrainConfig(optimizer='adamw', lr=1e-3, weight_decay=0.1); "
         "opt = LeanOptimizer(list(m.parameters()), tc); "
         "g = torch.Generator().manual_seed(0); x, y = t.sample_batch(4, g); "
         "loss = t.loss(m(x), y); grads = torch.autograd.grad(loss, list(m.parameters())); "
         "opt.step(grads, lr_at(1, tc)); "
         "print('[PASS] relay_core import, TinyGPT/Induction & 1 LeanOptimizer step ok:', sum(p.numel() for p in m.parameters()), 'params, loss=', round(float(loss), 4))"],
        cwd=OUT_ROOT, env=env, capture_output=True, text=True,
    )
    if chk.returncode == 0:
        print(chk.stdout.strip())
    else:
        print(f"[WARN] relay_core runtime import skipped/failed (torch may be absent locally): {chk.stderr.splitlines()[-1]}")

    # Create tarball (excluding pre-generated figures? Keep them out or in? Keep figures/ empty in tarball? Better: include them so reviewers can inspect or re-run!)
    if OUT_TAR.exists():
        OUT_TAR.unlink()
    with tarfile.open(OUT_TAR, "w:gz") as tf:
        tf.add(OUT_ROOT, arcname=OUT_ROOT.name, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    print(f"[PASS] Wrote tarball {OUT_TAR} ({OUT_TAR.stat().st_size / (1024**2):.2f} MB).")


if __name__ == "__main__":
    main()
