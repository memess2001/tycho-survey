"""Render docs/paper_relay/draft_v2.md into a clean, TMLR-style academic PDF via Chrome headless."""
from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "docs" / "paper_relay"
MD_PATH = PAPER_DIR / "draft_v2.md"
HTML_PATH = PAPER_DIR / "paper_relay_draft_v2.html"
PDF_PATH = PAPER_DIR / "paper_relay_draft_v2.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def format_inline(text: str) -> str:
    # Escape HTML first
    s = html.escape(text, quote=False)
    tokens: list[str] = []

    def _stash(html_frag: str) -> str:
        idx = len(tokens)
        tokens.append(html_frag)
        return f"\x00TOK{idx}\x00"

    # 1. Protect backtick code spans FIRST so wildcards like `IC-*` or `blocks.0.*`
    #    never collide with bold/italic markdown regexes.
    s = re.sub(r"`([^`]+)`", lambda m: _stash(f"<code>{m.group(1)}</code>"), s)

    # 2. Inline math $...$ -> clean academic math spans (also stashed so `j*` never triggers italics)
    def _math_repl(m: re.Match) -> str:
        expr = m.group(1)
        expr = re.sub(
            r"\\text\{([^}]*)\}",
            lambda x: '<span class="math-rm">' + x.group(1).replace("--", "–") + "</span>",
            expr,
        )
        expr = re.sub(
            r"\\mathrm\{([^}]*)\}",
            lambda x: '<span class="math-rm">' + x.group(1) + "</span>",
            expr,
        )
        expr = expr.replace(r"\ln", '<span class="math-rm">ln</span>')
        # Handle brace subscripts/superscripts first, then single-char ones (ignoring escaped \_)
        expr = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", expr)
        expr = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", expr)
        expr = re.sub(r"\^([0-9a-zA-Z\*])", r"<sup>\1</sup>", expr)
        expr = re.sub(r"(?<!\\)_([0-9a-zA-Z])", r"<sub>\1</sub>", expr)
        expr = re.sub(
            r"\\texttt\{([^}]*)\}",
            lambda x: '<code class="math-tt">' + x.group(1).replace(r"\_", "_") + "</code>",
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
            .replace(r"\cdot", "·")
            .replace(r"\to", "→")
            .replace(r"\iff", "⟺")
            .replace(r"\quad", " &nbsp; ")
            .replace(r"\max_\ell", "max<sub>ℓ</sub>")
            .replace(r"\sum_\ell", "∑<sub>ℓ</sub>")
            .replace(r"\sum", "∑")
            .replace(r"\ell", "ℓ")
            .replace(r"\delta", "δ")
            .replace(r"\alpha", "α")
            .replace(r"\kappa", "κ")
            .replace(r"\mathbb{R}", "ℝ")
            .replace(r"\Delta", "Δ")
            .replace(r"\nabla", "∇")
            .replace(r"\leftrightarrow", "↔")
            .replace(r"\,", " ")
            .replace(r"\mapsto", "↦")
            .replace(r"\theta", "θ")
            .replace(r"\sqrt{v}", "√v")
            .replace(r"j^\star", "j*")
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

    # 4. Restore protected code/math tokens
    for idx, frag in enumerate(tokens):
        s = s.replace(f"\x00TOK{idx}\x00", frag)
    return s


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()

        if not stripped:
            close_lists()
            i += 1
            continue

        if stripped == "---":
            close_lists()
            out.append("<hr />")
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            close_lists()
            inner = format_inline(f"${stripped[2:-2].strip()}$")
            out.append(f'<div class="disp-math">{inner}</div>')
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            close_lists()
            out.append(f'<h1 class="paper-title">{format_inline(stripped[2:])}</h1>')
            i += 1
            continue
        if stripped.startswith("## "):
            close_lists()
            title = stripped[3:]
            cls = "abstract-hdr" if title.lower() == "abstract" else ""
            out.append(f'<h2 class="{cls}">{format_inline(title)}</h2>')
            i += 1
            continue
        if stripped.startswith("### "):
            close_lists()
            out.append(f"<h3>{format_inline(stripped[4:])}</h3>")
            i += 1
            continue

        # Blockquote (meta / takeaway box)
        if stripped.startswith(">"):
            close_lists()
            qlines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                qlines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            qhtml = "<br />".join(format_inline(q) for q in qlines)
            cls = "takeaway" if "Takeaway" in qhtml else "meta-box"
            out.append(f'<div class="{cls}">{qhtml}</div>')
            continue

        # Image + optional italic caption on next non-empty line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            close_lists()
            alt, src = m_img.group(1), m_img.group(2)
            abs_src = (PAPER_DIR / src).resolve().as_uri()
            cap_html = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("*Figure "):
                cap_html = f'<figcaption>{format_inline(lines[j].strip()[1:-1])}</figcaption>'
                i = j + 1
            else:
                i += 1
            out.append(f'<figure><img src="{abs_src}" alt="{html.escape(alt)}" />{cap_html}</figure>')
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            close_lists()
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
            tbl = ['<div class="table-wrap"><table><thead><tr>']
            for h, al in zip(headers, aligns):
                tbl.append(f'<th style="text-align:{al}">{format_inline(h)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for cell, al in zip(r, aligns):
                    tbl.append(f'<td style="text-align:{al}">{format_inline(cell)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered list
        if stripped.startswith("- "):
            is_sub = ln.startswith("  ")
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append('<ul class="sub-ul">' if is_sub else "<ul>")
                in_ul = True
            out.append(f"<li>{format_inline(stripped[2:])}</li>")
            i += 1
            continue

        # Ordered list
        m_ol = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append(f'<ol start="{m_ol.group(1)}">')
                in_ol = True
            out.append(f"<li>{format_inline(m_ol.group(2))}</li>")
            i += 1
            continue

        # Normal paragraph (coalesce consecutive plain lines)
        close_lists()
        plines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith("#")
                or nxt.startswith(">")
                or nxt.startswith("- ")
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
    return "\n".join(out)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", type=Path, default=MD_PATH)
    ap.add_argument("--html", type=Path, default=HTML_PATH)
    ap.add_argument("--pdf", type=Path, default=PDF_PATH)
    args = ap.parse_args()

    md_text = args.md.read_text(encoding="utf-8")
    title_m = re.search(r"^#\s+(.*)$", md_text, re.M)
    doc_title = html.escape(title_m.group(1).strip()) if title_m else "Relay Paper Draft"
    body = md_to_html(md_text)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{doc_title}</title>
<style>
  @page {{
    size: letter;
    margin: 0.58in 0.70in 0.60in 0.70in;
    @bottom-center {{
      content: counter(page);
      font-family: 'Georgia', 'Times New Roman', serif;
      font-size: 9pt;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Georgia', 'Times New Roman', 'Palatino', serif;
    font-size: 9.5pt;
    line-height: 1.42;
    color: #111827;
    max-width: 7.2in;
    margin: 0 auto;
    padding: 0;
  }}
  h1.paper-title {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 16.5pt;
    font-weight: 700;
    line-height: 1.24;
    text-align: center;
    color: #0f172a;
    margin: 0 0 10pt 0;
    letter-spacing: -0.2px;
  }}
  .meta-box {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 8.5pt;
    line-height: 1.42;
    color: #475569;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 7pt 11pt;
    margin: 0 0 12pt 0;
  }}
  .takeaway {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 9.0pt;
    line-height: 1.45;
    color: #1e3a8a;
    background: #eff6ff;
    border-left: 3px solid #2563eb;
    border-radius: 3px;
    padding: 6.5pt 10pt;
    margin: 6pt 0 10pt 0;
    break-inside: avoid;
  }}
  h2 {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 12.2pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 2.5pt;
    margin: 15pt 0 6pt 0;
    break-after: avoid;
  }}
  h2.abstract-hdr {{
    text-align: center;
    border-bottom: none;
    font-size: 10.8pt;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 8pt;
  }}
  h3 {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 10.4pt;
    font-weight: 700;
    color: #1e293b;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 5.6pt 0; text-align: justify; }}
  ul, ol {{ margin: 2.5pt 0 6pt 18pt; padding: 0; }}
  ul.sub-ul {{ margin: 1.5pt 0 5pt 34pt; list-style-type: circle; }}
  li {{ margin-bottom: 3.0pt; text-align: justify; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 9pt 0; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2.5px;
    color: #0f172a;
    font-style: normal;
  }}
  .math {{ font-style: italic; font-family: 'Georgia', 'Times New Roman', serif; }}
  .math-rm {{ font-style: normal; }}
  .math-tt {{ font-style: normal; }}
  .disp-math {{
    text-align: center;
    font-size: 10.0pt;
    margin: 6pt 0 7pt 0;
    padding: 4pt 0;
    background: #fafafa;
    border-radius: 3px;
  }}
  figure {{
    margin: 7.5pt 0 9pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    max-width: 100%;
    height: auto;
    border: 1px solid #e5e7eb;
    border-radius: 4px;
  }}
  figcaption {{
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 8.4pt;
    line-height: 1.4;
    color: #475569;
    text-align: justify;
    margin-top: 4pt;
  }}
  .table-wrap {{
    margin: 7pt 0 10pt 0;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif;
    font-size: 8.0pt;
    line-height: 1.32;
  }}
  th {{
    background: #f8fafc;
    color: #0f172a;
    font-weight: 700;
    border-top: 1.4px solid #334155;
    border-bottom: 1.0px solid #64748b;
    padding: 4.5pt 5pt;
  }}
  td {{
    border-bottom: 0.6px solid #e2e8f0;
    padding: 3.8pt 5pt;
    color: #1f2937;
  }}
  tr:last-child td {{ border-bottom: 1.2px solid #334155; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
    args.html.write_text(doc, encoding="utf-8")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={args.pdf}", args.html.resolve().as_uri()],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    print(f"Rendered {args.pdf} ({args.pdf.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
