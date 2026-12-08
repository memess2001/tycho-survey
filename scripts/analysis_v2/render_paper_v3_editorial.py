"""Render docs/paper_relay/draft_v2.md into a publication-grade editorial monograph (v3).

Follows the global `editorial-print-design` skill strictly:
- Sumi ink (#191816), warm archival stone (#F6F3EC), single seal vermilion accent (#A63429)
- Offline-safe macOS editorial stack (Baskerville / Charter / Avenir Next / PT Mono)
- Running folio + high-contrast masthead + Tufte data strip + Booktabs 3-line tables
- Singular focal callout per major section (zero SaaS blue cards or rounded pills)
- 100% content fidelity to docs/paper_relay/draft_v2.md; never overwrites v2 artifacts.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "docs" / "paper_relay"
MD_PATH = PAPER_DIR / "draft_v2.md"
HTML_PATH = PAPER_DIR / "paper_relay_draft_v3.html"


def format_inline(text: str) -> str:
    """Convert inline Markdown + LaTeX math into crisp print HTML without collisions."""
    s = html.escape(text, quote=False)
    tokens: list[str] = []

    def _stash(frag: str) -> str:
        idx = len(tokens)
        tokens.append(frag)
        return f"\x00TOK{idx}\x00"

    # 1. Protect code spans first so wildcards (`IC-*`, `blocks.0.*`) never collide with * or **
    def _code_repl(m: re.Match) -> str:
        inner = m.group(1).replace("→", '<span class="arr">&thinsp;&rarr;&thinsp;</span>')
        return _stash(f"<code>{inner}</code>")

    s = re.sub(r"`([^`]+)`", _code_repl, s)

    # 2. Inline math $...$
    def _math_repl(m: re.Match) -> str:
        expr = m.group(1)
        expr = re.sub(
            r"\\texttt\{([^}]*)\}",
            lambda x: '<code class="math-tt">' + x.group(1).replace(r"\_", "_") + "</code>",
            expr,
        )
        expr = re.sub(
            r"\\text\{([^}]*)\}",
            lambda x: '<span class="math-rm">' + x.group(1) + "</span>",
            expr,
        )
        expr = re.sub(
            r"\\mathrm\{([^}]*)\}",
            lambda x: '<span class="math-rm">' + x.group(1) + "</span>",
            expr,
        )
        expr = (
            expr.replace(r"\sim", "∼")
            .replace(r"\dots", "…")
            .replace(r"\in", "∈")
            .replace(r"\ge", "≥")
            .replace(r"\le", "≤")
            .replace(r"\ne", "≠")
            .replace(r"\approx", "≈")
            .replace(r"\times", "×")
            .replace(r"\iff", "⟺")
            .replace(r"\quad", " &ensp; ")
            .replace(r"\max_\ell", "max<sub>ℓ</sub>")
            .replace(r"\sum_\ell", "∑<sub>ℓ</sub>")
            .replace(r"\ell", "ℓ")
            .replace(r"\delta", "δ")
            .replace(r"\theta", "θ")
            .replace(r"\sqrt{v}", "√v")
            .replace(r"j^\star", "j*")
            .replace(r"10^4", "10<sup>4</sup>")
            .replace(r"\{", "{")
            .replace(r"\}", "}")
            .replace(r"\_", "_")
        )
        return _stash(f'<span class="math">{expr}</span>')

    s = re.sub(r"\$([^$]+)\$", _math_repl, s)

    # 3. Bold + italic on remaining prose
    s = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)

    # 4. Restore stashed spans
    for idx, frag in enumerate(tokens):
        s = s.replace(f"\x00TOK{idx}\x00", frag)
    return s


def format_title_nowrap(title: str) -> str:
    """Protect hyphenated technical identifiers in the masthead headline from ugly line splits."""
    s = format_inline(title)
    for tok in ("Layer-0", "2-Layer"):
        s = s.replace(tok, f'<span style="white-space:nowrap">{tok}</span>')
    return s


def parse_section_heading(raw_title: str) -> tuple[str, str, str]:
    """Return (index_badge, display_title, extra_class) for monograph section headers."""
    t = raw_title.strip()
    if t.lower() == "abstract":
        return ("00", "Abstract", "abstract-sec")
    m_num = re.match(r"^(\d+)\.\s+(.*)$", t)
    if m_num:
        idx = f"{int(m_num.group(1)):02d}"
        return (idx, m_num.group(2), "")
    if t.lower() == "references":
        return ("REF", "References", "refs-sec")
    m_app = re.match(r"^Appendix\s+([A-Z])\.\s+(.*)$", t)
    if m_app:
        return (f"APP {m_app.group(1)}", m_app.group(2), "app-sec")
    return ("§", t, "")


def md_to_editorial_html(md_text: str) -> tuple[str, list[str], str]:
    """Parse draft_v2.md into (title_html, meta_lines, body_html) with 100% content fidelity."""
    lines = md_text.splitlines()
    title_raw = ""
    meta_lines: list[str] = []
    out: list[str] = []

    i = 0
    # Extract H1 title and opening metadata blockquote so we can render them in the editorial masthead
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("# ") and not title_raw:
            title_raw = s[2:].strip()
            i += 1
            continue
        if s.startswith(">") and not out:
            while i < len(lines) and lines[i].strip().startswith(">"):
                meta_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            continue
        if s == "---" and not out:
            i += 1
            continue
        break

    in_ul = False
    in_ol = False
    in_refs = False
    in_abstract = False
    table_counter = 0

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    TABLE_CAPTIONS = {
        1: ("Table 1.", "Phase 2 Layer-0 sub-branch asymmetry and blind width confirmation (24 fresh held-out seeds 1048–1071 per cell)."),
        2: ("Table 2.", "Causal dissection across 288 paired literature-control runs (Wave 1 + Wave 2, seeds 1048–1071 vs. M1-base and M1-both05)."),
        3: ("Table 3.", "Modern architectural boundaries: RoPE learning-rate shift and 4-layer depth breakdown (fresh seeds 1048–1071)."),
    }

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            close_lists()
            inner = format_inline(f"${stripped[2:-2].strip()}$")
            out.append(f'<div class="disp-math">{inner}</div>')
            i += 1
            continue

        # Section H2
        if stripped.startswith("## "):
            close_lists()
            if in_abstract:
                out.append("</div>")
                in_abstract = False
            idx, sec_title, extra_cls = parse_section_heading(stripped[3:])
            in_refs = extra_cls == "refs-sec"
            cls_attr = f" {extra_cls}" if extra_cls else ""
            out.append(
                f'<div class="sec-head{cls_attr}">'
                f'<span class="sec-idx">{idx}</span>'
                f"<h2>{format_inline(sec_title)}</h2>"
                f"</div>"
            )
            if extra_cls == "abstract-sec":
                out.append('<div class="abstract-body">')
                in_abstract = True
            i += 1
            continue

        # Subsection H3
        if stripped.startswith("### "):
            close_lists()
            raw_h3 = stripped[4:].strip()
            m_sub = re.match(r"^(\d+\.\d+)\s+(.*)$", raw_h3)
            if m_sub:
                out.append(
                    f'<h3><span class="sub-idx">{m_sub.group(1)}</span> '
                    f"{format_inline(m_sub.group(2))}</h3>"
                )
            else:
                out.append(f"<h3>{format_inline(raw_h3)}</h3>")
            i += 1
            continue

        # Blockquote -> Singular editorial focal callout (warm stone + vermilion left bar)
        if stripped.startswith(">"):
            close_lists()
            qlines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                qlines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            raw_q = " ".join(qlines)
            m_tk = re.match(r"^\*\*Section Takeaway:\*\*\s*(.*)$", raw_q)
            if m_tk:
                out.append(
                    '<div class="focal-note">'
                    '<span class="focal-label">Section Takeaway</span>'
                    f"{format_inline(m_tk.group(1))}"
                    "</div>"
                )
            else:
                out.append(f'<div class="focal-note">{format_inline(raw_q)}</div>')
            continue

        # Figure + italic caption
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            if in_abstract:
                out.append("</div>")
                in_abstract = False
            alt, src = m_img.group(1), m_img.group(2)
            cap_html = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Figure "):
                cap_raw = lines[j].strip()[1:-1]
                m_fig = re.match(r"^(Figure\s+\d+\.)\s*(.*)$", cap_raw)
                if m_fig:
                    cap_html = (
                        f'<figcaption><span class="fig-lbl">{m_fig.group(1).upper()}</span> '
                        f"{format_inline(m_fig.group(2))}</figcaption>"
                    )
                else:
                    cap_html = f"<figcaption>{format_inline(cap_raw)}</figcaption>"
                i = j + 1
            else:
                i += 1
            out.append(
                f'<figure class="plate">'
                f'<div class="plate-frame"><img src="{html.escape(src)}" alt="{html.escape(alt)}" /></div>'
                f"{cap_html}</figure>"
            )
            continue

        # Booktabs 3-Line Academic Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists()
            table_counter += 1
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            aligns_raw = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1

            cap_pair = TABLE_CAPTIONS.get(table_counter)
            tbl = ['<div class="table-block">']
            if cap_pair:
                tbl.append(
                    f'<div class="table-cap"><span class="tbl-lbl">{cap_pair[0].upper()}</span> '
                    f"{html.escape(cap_pair[1])}</div>"
                )
            tbl.append('<table class="booktabs"><thead><tr>')
            for h, al in zip(headers, aligns):
                tbl.append(f'<th style="text-align:{al}">{format_inline(h)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                # Subtle emphasis row for key winning interventions (bold cell ID in markdown)
                is_hi = bool(r) and (
                    "**`LC2-" in r[0]
                    or "`M1-both05`" in r[0]
                    or "`M2b-d128-both025`" in r[0]
                    or "`D1-rope-24k`" in r[0]
                )
                row_cls = ' class="row-hi"' if is_hi else ""
                tbl.append(f"<tr{row_cls}>")
                for ci, (cell, al) in enumerate(zip(r, aligns)):
                    h_low = headers[ci].lower() if ci < len(headers) else ""
                    if ci == 0:
                        td_cls = ' class="cell-id"'
                    elif "b_t" in h_low or "med" in h_low or "steps" in h_low or "r₁" in h_low or "cats" in h_low:
                        td_cls = ' class="cell-num"'
                    else:
                        td_cls = ""
                    tbl.append(f'<td{td_cls} style="text-align:{al}">{format_inline(cell)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Nested unordered sub-bullet (2-space indented `- `)
        if ln.startswith("  - "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f'<li class="sub-li">{format_inline(stripped[2:])}</li>')
            i += 1
            continue

        # Nested ordered sub-bullet (2-space indented `1. `)
        m_sub_ol = re.match(r"^  (\d+)\.\s+(.*)$", ln)
        if m_sub_ol:
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(
                f'<li class="sub-li"><span class="sub-num">{m_sub_ol.group(1)}.</span> '
                f"{format_inline(m_sub_ol.group(2))}</li>"
            )
            i += 1
            continue

        # Top-level unordered list
        if stripped.startswith("- "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                ul_cls = ' class="ref-list"' if in_refs else ""
                out.append(f"<ul{ul_cls}>")
                in_ul = True
            out.append(f"<li>{format_inline(stripped[2:])}</li>")
            i += 1
            continue

        # Top-level ordered list
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{format_inline(m_ol.group(2))}</li>")
            i += 1
            continue

        # Normal paragraph (coalesce consecutive plain lines)
        close_lists()
        plines = [stripped]
        i += 1
        while i < len(lines):
            nxt_raw = lines[i]
            nxt = nxt_raw.strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("- ")
                or nxt_raw.startswith("  - ")
                or nxt.startswith("|")
                or nxt.startswith("![")
                or nxt.startswith("$$")
                or nxt == "---"
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            plines.append(nxt)
            i += 1
        out.append(f"<p>{format_inline(' '.join(plines))}</p>")

    close_lists()
    if in_abstract:
        out.append("</div>")
    return title_raw, meta_lines, "\n".join(out)


def main() -> None:
    title_raw, meta_lines, body_html = md_to_editorial_html(MD_PATH.read_text(encoding="utf-8"))
    meta_html = " ".join(format_inline(m) for m in meta_lines)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{html.escape(title_raw)} — Editorial Edition v3</title>
<style>
  /* ==========================================================================
     Editorial Print Design System (Monograph / Journal Aesthetic — Edition v3)
     Sumi ink (#191816) · Warm archival stone (#F6F3EC) · Seal vermilion (#A63429)
     ========================================================================== */
  @page {{
    size: A4;
    margin: 16.5mm 18mm 17mm 18mm;
    @top-left {{
      content: "WORKING DRAFT v0.2 · EDITORIAL EDITION v3";
      font-family: "Avenir Next", "Helvetica Neue", -apple-system, sans-serif;
      font-size: 6.3pt;
      font-weight: 600;
      letter-spacing: 0.85px;
      color: #615c54;
      border-bottom: 0.5px solid #d8d2c5;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-center {{
      content: "";
      border-bottom: 0.5px solid #d8d2c5;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "LAYER-0 KINETIC SWITCHES IN 2-LAYER TRANSFORMERS";
      font-family: "Avenir Next", "Helvetica Neue", -apple-system, sans-serif;
      font-size: 6.3pt;
      font-weight: 500;
      letter-spacing: 0.7px;
      color: #615c54;
      border-bottom: 0.5px solid #d8d2c5;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "PT Mono", Menlo, monospace;
      font-size: 7.5pt;
      color: #615c54;
      padding-top: 4pt;
    }}
  }}
  @page :first {{
    margin-top: 12.5mm;
    @top-left {{ content: none; border: none; }}
    @top-center {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}

  :root {{
    --paper: #ffffff;
    --ink: #191816;
    --ink-soft: #2e2c28;
    --muted: #615c54;
    --accent: #a63429;       /* Seal vermilion */
    --rule-strong: #191816;
    --rule: #d8d2c5;
    --paper-tint: #f6f3ec;   /* Warm archival stone */

    --font-display: Baskerville, "Hoefler Text", Georgia, serif;
    --font-body: Charter, "Iowan Old Style", Georgia, serif;
    --font-sans: "Avenir Next", "Helvetica Neue", -apple-system, sans-serif;
    --font-mono: "PT Mono", Menlo, monospace;
  }}

  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}

  body {{
    font-family: var(--font-body);
    font-size: 9.45pt;
    line-height: 1.50;
    color: var(--ink-soft);
    background: var(--paper);
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
  }}

  /* Running Top Folio (Page 1 Monograph Header Bar) */
  .folio {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-family: var(--font-sans);
    font-size: 6.7pt;
    font-weight: 600;
    letter-spacing: 1.0px;
    text-transform: uppercase;
    color: var(--muted);
    border-top: 2px solid var(--accent);
    border-bottom: 0.6px solid var(--rule);
    padding: 4.5pt 0;
    margin-bottom: 9pt;
  }}
  .folio .series {{
    color: var(--accent);
    font-weight: 700;
  }}

  /* Editorial Masthead */
  header.masthead {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14pt;
    padding-bottom: 8pt;
    border-bottom: 1.4px solid var(--rule-strong);
    margin-bottom: 7.5pt;
  }}
  header.masthead h1 {{
    font-family: var(--font-display);
    font-size: 15.2pt;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.15;
    letter-spacing: -0.25px;
    max-width: 78%;
  }}
  header.masthead .byline {{
    text-align: right;
    font-family: var(--font-sans);
    font-size: 7.2pt;
    color: var(--muted);
    line-height: 1.40;
    white-space: nowrap;
    padding-bottom: 1pt;
  }}
  header.masthead .byline .author {{
    font-family: var(--font-body);
    font-size: 8.8pt;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 1pt;
  }}
  header.masthead .byline .target {{
    color: var(--accent);
    font-weight: 600;
    letter-spacing: 0.2px;
  }}

  /* Archival Provenance Line (Anti-card-itis: pure typographic rule, zero box) */
  .provenance {{
    font-family: var(--font-sans);
    font-size: 7.5pt;
    line-height: 1.42;
    color: var(--muted);
    margin-bottom: 8.5pt;
  }}
  .provenance strong {{
    color: var(--ink);
    font-weight: 600;
  }}

  /* Tufte Open Typographic Data Strip (4 headline quantitative takeaways) */
  .data-strip {{
    display: grid;
    grid-template-columns: 0.85fr 1.05fr 1.18fr 0.96fr;
    gap: 9pt;
    padding: 6.5pt 0;
    margin-bottom: 12pt;
    border-top: 0.9px solid var(--rule-strong);
    border-bottom: 0.6px solid var(--rule);
    break-inside: avoid;
  }}
  .metric {{
    padding-right: 6pt;
  }}
  .metric:not(:last-child) {{
    border-right: 0.55px solid var(--rule);
  }}
  .metric .num {{
    font-family: var(--font-mono);
    font-size: 8.8pt;
    font-weight: 700;
    color: var(--accent);
    line-height: 1.2;
    white-space: nowrap;
    margin-bottom: 2pt;
  }}
  .metric .cap {{
    font-family: var(--font-sans);
    font-size: 6.55pt;
    color: var(--muted);
    line-height: 1.28;
  }}

  /* Section Headings: Accent Monospace Index + Baskerville Serif + Hairline */
  .sec-head {{
    display: flex;
    align-items: baseline;
    gap: 7pt;
    margin-top: 15pt;
    margin-bottom: 7pt;
    padding-bottom: 3pt;
    border-bottom: 0.65px solid var(--rule);
    break-after: avoid;
  }}
  .sec-head.abstract-sec {{
    margin-top: 2pt;
  }}
  .sec-idx {{
    font-family: var(--font-mono);
    font-size: 7.8pt;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.5px;
    flex-shrink: 0;
  }}
  .sec-head h2 {{
    font-family: var(--font-display);
    font-size: 12.0pt;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.18;
    letter-spacing: -0.1px;
  }}

  h3 {{
    font-family: var(--font-display);
    font-size: 10.2pt;
    font-weight: 700;
    color: var(--ink);
    margin-top: 10pt;
    margin-bottom: 4.5pt;
    line-height: 1.25;
    break-after: avoid;
  }}
  h3 .sub-idx {{
    font-family: var(--font-mono);
    font-size: 8.2pt;
    font-weight: 700;
    color: var(--accent);
    margin-right: 2pt;
  }}

  /* Running Prose & Lists */
  p {{
    margin-bottom: 6.2pt;
    text-align: justify;
    hyphens: auto;
  }}
  strong {{
    color: var(--ink);
    font-weight: 700;
  }}
  .abstract-body {{
    font-size: 9.15pt;
    line-height: 1.48;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 16pt;
    padding: 0;
  }}
  li {{
    margin-bottom: 4pt;
    text-align: justify;
    hyphens: auto;
  }}
  li::marker {{
    font-family: var(--font-mono);
    font-size: 8.2pt;
    font-weight: 700;
    color: var(--accent);
  }}
  li.sub-li {{
    list-style-type: none;
    margin-left: 10pt;
    padding-left: 8pt;
    border-left: 0.6px solid var(--rule);
    font-size: 9.0pt;
  }}
  li.sub-li .sub-num {{
    font-family: var(--font-mono);
    font-size: 8.0pt;
    font-weight: 700;
    color: var(--accent);
    margin-right: 2pt;
  }}

  /* Inline Code (subtle archival stone, zero chunky pill look) & Math */
  code {{
    font-family: var(--font-mono);
    font-size: 8.0pt;
    background: var(--paper-tint);
    padding: 0.4pt 2.2pt;
    border-radius: 1.5pt;
    color: var(--ink);
    font-style: normal;
  }}
  code .arr {{
    font-family: var(--font-sans);
    font-weight: 600;
  }}
  .math {{
    font-style: italic;
    font-family: var(--font-body);
    color: var(--ink);
  }}
  .math-rm, .math-tt {{
    font-style: normal;
  }}
  .disp-math {{
    text-align: center;
    font-size: 9.8pt;
    margin: 7pt 0 8pt 0;
    padding: 5.5pt 10pt;
    border-top: 0.55px solid var(--rule);
    border-bottom: 0.55px solid var(--rule);
    background: var(--paper-tint);
    break-inside: avoid;
  }}

  /* Singular Focal Callout (Warm Archival Stone + Vermilion Rule, max 1 per section) */
  .focal-note {{
    background: var(--paper-tint);
    border-left: 2.4px solid var(--accent);
    padding: 6.5pt 10pt;
    margin: 5pt 0 9pt 0;
    font-size: 8.95pt;
    line-height: 1.46;
    color: var(--ink);
    break-inside: avoid;
  }}
  .focal-label {{
    font-family: var(--font-sans);
    font-size: 6.45pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.85px;
    color: var(--accent);
    display: block;
    margin-bottom: 2.5pt;
  }}

  /* Print Plates (Figures) */
  figure.plate {{
    margin: 9pt 0 11pt 0;
    break-inside: avoid;
  }}
  .plate-frame {{
    padding: 4pt;
    border-top: 0.7px solid var(--rule);
    border-bottom: 0.7px solid var(--rule);
    background: #ffffff;
  }}
  figure.plate img {{
    display: block;
    width: 100%;
    height: auto;
  }}
  figcaption {{
    font-family: var(--font-sans);
    font-size: 7.75pt;
    line-height: 1.42;
    color: var(--muted);
    text-align: justify;
    margin-top: 5pt;
  }}
  figcaption strong {{
    color: var(--ink);
    font-weight: 600;
  }}
  figcaption code {{
    font-size: 7.2pt;
  }}
  .fig-lbl {{
    font-family: var(--font-mono);
    font-size: 7.3pt;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.45px;
    margin-right: 3pt;
  }}

  /* Booktabs 3-Line Academic Tables */
  .table-block {{
    margin: 8pt 0 11pt 0;
    break-inside: avoid;
  }}
  .table-cap {{
    font-family: var(--font-sans);
    font-size: 7.7pt;
    line-height: 1.38;
    color: var(--muted);
    margin-bottom: 4pt;
  }}
  .tbl-lbl {{
    font-family: var(--font-mono);
    font-size: 7.25pt;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.45px;
    margin-right: 3pt;
  }}
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-sans);
    font-size: 7.45pt;
    line-height: 1.32;
    border-top: 1.4px solid var(--rule-strong);
    border-bottom: 1.4px solid var(--rule-strong);
  }}
  table.booktabs thead th {{
    font-size: 6.65pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--ink);
    background: var(--paper-tint);
    padding: 4.5pt 4.5pt;
    border-bottom: 0.9px solid var(--rule-strong);
    vertical-align: bottom;
  }}
  table.booktabs thead th code {{
    font-size: 6.5pt;
    background: transparent;
    padding: 0;
    text-transform: none;
    letter-spacing: 0;
  }}
  table.booktabs tbody td {{
    padding: 3.8pt 4.5pt;
    border-bottom: 0.55px solid var(--rule);
    vertical-align: top;
    color: var(--ink-soft);
  }}
  table.booktabs tbody tr:last-child td {{
    border-bottom: none;
  }}
  table.booktabs tbody tr.row-hi td {{
    background: #fbf9f4;
  }}
  table.booktabs td.cell-id {{
    font-family: var(--font-mono);
    font-size: 6.85pt;
    color: var(--ink);
    white-space: nowrap;
  }}
  table.booktabs td.cell-num {{
    white-space: nowrap;
  }}
  table.booktabs td code {{
    font-size: 6.95pt;
    background: transparent;
    padding: 0;
  }}
  table.booktabs tbody tr.row-hi td strong {{
    color: var(--accent);
  }}

  /* References & Colophon */
  ul.ref-list {{
    list-style: none;
    margin: 4pt 0 8pt 0;
    padding: 0;
    column-count: 1;
  }}
  ul.ref-list li {{
    font-family: var(--font-sans);
    font-size: 7.9pt;
    line-height: 1.40;
    color: var(--ink-soft);
    padding-left: 12pt;
    text-indent: -12pt;
    margin-bottom: 3.2pt;
    text-align: left;
  }}

  footer.colophon {{
    margin-top: 12pt;
    padding-top: 5.5pt;
    border-top: 1.1px solid var(--rule-strong);
    font-family: var(--font-sans);
    font-size: 6.8pt;
    color: var(--muted);
    line-height: 1.38;
    display: flex;
    justify-content: space-between;
    gap: 12pt;
    break-inside: avoid;
  }}
  footer.colophon .c-tag {{
    font-family: var(--font-mono);
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.4px;
  }}
</style>
</head>
<body>

<div class="folio">
  <span class="series">Working Draft v0.2 &middot; Editorial Edition v3 &middot; Workshop / TMLR Monograph</span>
  <span>8 December 2026</span>
</div>

<header class="masthead">
  <h1>{format_title_nowrap(title_raw)}</h1>
  <div class="byline">
    <div class="author">HONG Zhe</div>
    SOKENDAI / NII (Sugiyama Lab)<br />
    <span class="target">Prepared for Prof. Mahito Sugiyama&rsquo;s Review</span>
  </div>
</header>

<div class="provenance">
  {meta_html}
</div>

<div class="data-strip">
  <div class="metric">
    <div class="num">2,770 runs</div>
    <div class="cap">Pre-registered held-out seeds across 4 waves; independent 2-agent audit</div>
  </div>
  <div class="metric">
    <div class="num">0/72 &rarr; 91/96</div>
    <div class="cap">2L abs-pos + MLP collapse vs. joint Layer-0 rescue (blind d=128: 24/24)</div>
  </div>
  <div class="metric">
    <div class="num">0 &rarr; 1 &rarr; 19 &rarr; 23/24</div>
    <div class="cap">Pure L0-output LR sweep (vs. 1&ndash;4/24 across all L0 init-only doses)</div>
  </div>
  <div class="metric">
    <div class="num">24/24 &middot; 15 vs 14</div>
    <div class="cap">4L RoPE completely relay-free; 4L abs-pos Layer-0/1 scaling yields no gain</div>
  </div>
</div>

{body_html}

<footer class="colophon">
  <div>
    <span class="c-tag">COLOPHON</span> &ensp;
    Typeset from <code>docs/paper_relay/draft_v2.md</code> in Editorial Monograph style (v3 edition; v2 draft preserved unchanged).
    Repository branch <code>v3-roadmap</code> &middot; frozen Phase-1/2 archive <code>origin/relay-confirm</code> (<code>88aeb84</code>).
  </div>
  <div style="white-space:nowrap; text-align:right;">
    <strong>Edition v3</strong> &middot; A4 Monograph
  </div>
</footer>

</body>
</html>
"""
    HTML_PATH.write_text(doc, encoding="utf-8")
    print(f"Wrote {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
