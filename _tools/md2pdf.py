"""Render Markdown to PDF through a headless Chromium print.

Supports the subset of Markdown and LaTeX used in this project's documents:
ATX headings, paragraphs, bullet lists, tables, fenced code blocks, emphasis,
inline code, images and ``\\( ... \\)`` / ``\\[ ... \\]`` math. Images are
inlined as data URIs so the intermediate HTML has no relative dependencies.

Command line:
    python _tools/md2pdf.py milestone_report.md milestone_report.pdf

Library:
    from md2pdf import render_markdown, wrap_document, print_pdf
"""
from __future__ import annotations

import base64
import html
import re
import subprocess
import sys
from pathlib import Path

BROWSERS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)

TEX_COMMANDS = {
    r"\mathbb{E}": "<b>E</b>",
    r"\psi": "ψ",
    r"\sigma": "σ",
    r"\top": "<sup>T</sup>",
    r"\ln": "ln",
    r"\det": "det",
    r"\in": "∈",
    r"\cdot": "·",
    r"\times": "×",
    r"\le": "≤",
    r"\ge": "≥",
    r"\approx": "≈",
    r"\{": "{",
    r"\}": "}",
    r"\%": "%",
    r"\,": "\u2009",
    r"\;": " ",
    r"\!": "",
}

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact;
    print-color-adjust: exact; }
body { font-family: Georgia, "Times New Roman", serif; font-size: 11pt;
       line-height: 1.55; color: #111; margin: 0; }
h1 { font-size: 19pt; line-height: 1.3; text-align: center; margin: 0 0 14pt 0; }
h1.part { text-align: left; font-size: 16pt; margin: 0 0 4pt 0;
          padding-bottom: 5pt; border-bottom: 1.5pt solid #222; }
h1.part + .part-note { margin: 8pt 0 16pt 0; font-size: 9pt; color: #555; }
h1.part + h2 { margin-top: 14pt; }
h2 { font-size: 13pt; margin: 20pt 0 7pt 0; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 5pt 0; page-break-after: avoid; }
p { margin: 0 0 8pt 0; text-align: justify; }
ul { margin: 0 0 9pt 0; padding-left: 20pt; }
li { margin-bottom: 3pt; text-align: justify; }
code { font-family: Consolas, "Courier New", monospace; font-size: 0.88em;
       background: #f2f2f2; padding: 0 1px; border-radius: 2px; }
.math { font-family: "Cambria Math", Cambria, Georgia, serif; font-style: italic; }
.math b { font-style: normal; }
.math.display { display: block; text-align: center; margin: 12pt 0;
                 font-size: 11.5pt; }
figure { margin: 14pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figure.compact img { max-width: 78%; }
figcaption { font-size: 9pt; color: #333; text-align: left; margin-top: 6pt;
             line-height: 1.45; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt 0;
        font-size: 9.6pt; }
th, td { border: 0.6pt solid #999; padding: 4pt 6pt; text-align: left;
         vertical-align: top; }
th { background: #eeeeee; font-weight: bold; }
td code, th code { background: transparent; padding: 0; }
pre.fence { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
            background: #f6f6f6; border: 0.6pt solid #ddd; padding: 7pt 9pt;
            line-height: 1.4; white-space: pre-wrap; page-break-inside: avoid;
            margin: 4pt 0 12pt 0; }
.part-break { page-break-before: always; }
table.listing { font-size: 7.9pt; margin: 6pt 0 0 0; }
table.listing td { border: none; padding: 0 0 0 2pt; vertical-align: top;
                   font-family: Consolas, "Courier New", monospace;
                   line-height: 1.33; white-space: pre-wrap;
                   word-break: break-word; }
table.listing td.ln { width: 26pt; text-align: right; color: #999;
                      padding-right: 8pt; white-space: nowrap; }
table.listing tr { page-break-inside: avoid; }
.listing-title { font-family: Consolas, "Courier New", monospace;
                 font-size: 9pt; background: #1f2933; color: #fff;
                 padding: 4pt 8pt; margin: 14pt 0 0 0;
                 page-break-after: avoid; }
.meta { font-size: 9.5pt; color: #555; margin: 0 0 10pt 0; }
.cover { text-align: center; padding-top: 38mm; }
.cover h1 { font-size: 24pt; margin-bottom: 6pt; }
.cover p { text-align: center; }
.cover .subtitle { font-size: 13pt; margin: 0 0 4pt 0; }
.cover .rule { width: 40%; margin: 18pt auto; border-top: 0.8pt solid #888; }
.cover .meta { font-size: 10pt; }
.contents { display: block; width: 66%; margin: 26pt auto 0; text-align: left; }
.contents h2 { font-size: 11pt; margin: 0 0 6pt 0; border: none; }
.contents ol { margin: 0; padding-left: 16pt; font-size: 10pt; }
.contents li { margin-bottom: 3pt; text-align: left; }
.contents p { text-align: left; }
"""


def tex_to_html(tex: str) -> str:
    """Convert the small LaTeX subset used in the documents to inline HTML."""
    text = tex
    for command, replacement in TEX_COMMANDS.items():
        text = text.replace(command, replacement)
    text = text.replace(r"\left", "").replace(r"\right", "")

    def script(match: re.Match[str], tag: str) -> str:
        return f"<{tag}>{match.group(1)}</{tag}>"

    text = re.sub(r"\^\{([^{}]*)\}", lambda m: script(m, "sup"), text)
    text = re.sub(r"_\{([^{}]*)\}", lambda m: script(m, "sub"), text)
    text = re.sub(r"\^(\w)", r"<sup>\1</sup>", text)
    text = re.sub(r"_(\w)", r"<sub>\1</sub>", text)
    return text.replace("\\", "")


def inline(text: str) -> str:
    """Render inline Markdown inside one already HTML-escaped line."""
    text = re.sub(
        r"\\\[(.+?)\\\]",
        lambda m: f'<span class="math display">{tex_to_html(m.group(1))}</span>',
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\\\((.+?)\\\)",
        lambda m: f'<span class="math">{tex_to_html(m.group(1))}</span>',
        text,
        flags=re.S,
    )
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    return text


def image_tag(alt: str, source: str, base: Path, *, compact: bool = False) -> str:
    """Inline a referenced image as a data URI inside a figure element."""
    path = (base / source).resolve()
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    css_class = ' class="compact"' if compact else ""
    return (
        f'<figure{css_class}><img alt="{html.escape(alt)}" '
        f'src="data:image/png;base64,{payload}"></figure>'
    )


def is_table_separator(line: str) -> bool:
    """True for a Markdown table alignment row such as ``| --- | ---: |``."""
    return bool(re.match(r"^\|(?:\s*:?-{3,}:?\s*\|)+$", line))


def render_table(rows: list[str]) -> str:
    """Turn pipe-delimited rows into a styled HTML table."""
    def cells(row: str) -> list[str]:
        return [cell.strip() for cell in row.strip().strip("|").split("|")]

    header = cells(rows[0])
    aligns = []
    for spec in cells(rows[1]):
        if spec.startswith(":") and spec.endswith(":"):
            aligns.append("center")
        elif spec.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    out = ["<table><thead><tr>"]
    for index, cell in enumerate(header):
        align = aligns[index] if index < len(aligns) else "left"
        out.append(
            f'<th style="text-align:{align}">{inline(html.escape(cell))}</th>'
        )
    out.append("</tr></thead><tbody>")
    for row in rows[2:]:
        out.append("<tr>")
        for index, cell in enumerate(cells(row)):
            align = aligns[index] if index < len(aligns) else "left"
            out.append(
                f'<td style="text-align:{align}">{inline(html.escape(cell))}</td>'
            )
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def render_markdown(markdown: str, base: Path, *, offset: int = 0) -> str:
    """Convert Markdown text to an HTML fragment.

    ``offset`` shifts heading levels so a document title can sit below a part
    heading.
    """
    blocks: list[str] = []
    paragraph: list[str] = []
    list_items: list[str] = []
    lines = markdown.splitlines()

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(f"<p>{inline(html.escape(' '.join(paragraph)))}</p>")
            paragraph.clear()

    def flush_list() -> None:
        if list_items:
            items = "".join(
                f"<li>{inline(html.escape(item))}</li>" for item in list_items
            )
            blocks.append(f"<ul>{items}</ul>")
            list_items.clear()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("```"):
            flush_paragraph()
            flush_list()
            index += 1
            body: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                body.append(lines[index])
                index += 1
            index += 1
            blocks.append(
                f'<pre class="fence"><code>{html.escape(chr(10).join(body))}'
                "</code></pre>"
            )
            continue
        if line.startswith("|") and index + 1 < len(lines):
            if is_table_separator(lines[index + 1].strip()):
                flush_paragraph()
                flush_list()
                rows = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    rows.append(lines[index].strip())
                    index += 1
                blocks.append(render_table(rows))
                continue
        if not line:
            flush_paragraph()
            flush_list()
            index += 1
            continue
        if line.startswith("- "):
            flush_paragraph()
            list_items.append(line[2:].strip())
            index += 1
            continue
        flush_list()
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            flush_paragraph()
            level = min(len(heading.group(1)) + offset, 6)
            blocks.append(
                f"<h{level}>{inline(html.escape(heading.group(2)))}</h{level}>"
            )
            index += 1
            continue
        image = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if image:
            flush_paragraph()
            blocks.append(image_tag(image.group(1), image.group(2), base))
            index += 1
            continue
        caption = re.match(r"^\*(?!\*)(.+?)\*(.*)$", line)
        if caption:
            flush_paragraph()
            text = caption.group(1) + caption.group(2)
            previous = (
                blocks.pop() if blocks and blocks[-1].endswith("</figure>") else None
            )
            if previous is not None:
                blocks.append(
                    f'{previous[:-len("</figure>")]}'
                    f"<figcaption>{inline(html.escape(text))}"
                    "</figcaption></figure>"
                )
            else:
                blocks.append(f"<p><i>{inline(html.escape(text))}</i></p>")
            index += 1
            continue
        paragraph.append(line)
        index += 1

    flush_paragraph()
    flush_list()
    return "\n".join(blocks)


def wrap_document(body: str, title: str = "Milestone Report") -> str:
    """Wrap an HTML fragment into a complete printable document."""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>"
    )


def find_browser() -> str:
    """Return the first installed Chromium-based browser path."""
    for candidate in BROWSERS:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("No Edge or Chrome installation was found")


def print_pdf(document: str, target: Path) -> None:
    """Write the HTML next to the target and print it to PDF."""
    target = target.resolve()
    workdir = target.parent / "_build"
    workdir.mkdir(exist_ok=True)
    page = workdir / "report.html"
    page.write_text(document, encoding="utf-8")
    subprocess.run(
        [
            find_browser(),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--user-data-dir={workdir / 'profile'}",
            f"--print-to-pdf={target}",
            page.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=240,
    )


def main(argv: list[str]) -> int:
    """Convert argv[1] to a PDF named argv[2]."""
    if len(argv) != 3:
        print(__doc__)
        return 2
    source = Path(argv[1]).resolve()
    target = Path(argv[2]).resolve()
    document = wrap_document(
        render_markdown(source.read_text(encoding="utf-8"), source.parent),
        source.stem,
    )
    print_pdf(document, target)
    print(f"wrote {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
