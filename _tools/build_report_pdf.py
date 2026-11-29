"""Render report.md to the course PDF format.

Formatting follows Section 1.3 of the course project page: A4, Times New
Roman 12 pt, 2.5 cm margins, single-line spacing. Figures use the two PNGs
written by plot_report_figures.py.

Usage:
    python _tools/build_report_pdf.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from md2pdf import print_pdf, render_markdown, wrap_document  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "report.md"
TARGET = ROOT / "Project_Report.pdf"

CSS = '''
@page { size: A4; margin: 25mm; }
* { box-sizing: border-box; -webkit-print-color-adjust: exact;
    print-color-adjust: exact; }
body { font-family: "Times New Roman", Times, serif; font-size: 12pt;
       line-height: 1.14; color: #000; margin: 0; text-align: justify;
       hyphens: auto; }
h1 { font-size: 14pt; line-height: 1.25; text-align: center;
     margin: 0 0 5pt 0; font-weight: bold; }
h2 { font-size: 12pt; margin: 8.5pt 0 3pt 0; font-weight: bold; }
h3 { font-size: 12pt; margin: 7pt 0 2pt 0; font-weight: bold;
     font-style: italic; }
p { margin: 0 0 4.6pt 0; }
ul { margin: 0 0 5pt 0; padding-left: 18pt; }
li { margin-bottom: 2pt; }
code { font-family: "Courier New", monospace; font-size: 10.5pt; }
figure { margin: 3pt 0 3pt 0; text-align: center; page-break-inside: avoid; }
figure img { width: 100%; }
figcaption { font-size: 9.5pt; line-height: 1.15; text-align: justify;
             margin-top: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 10pt;
        margin: 5pt 0 5pt 0; line-height: 1.1; page-break-inside: avoid; }
th, td { border: 0.5pt solid #444; padding: 2pt 2.5pt; text-align: left; }
th { background: #f0f0f0; font-weight: bold; }
tr { page-break-inside: avoid; }
.refs { font-size: 10pt; }
.refs-break { page-break-before: always; }
'''


def main() -> int:
    """Build Project_Report.pdf next to the report source."""
    markdown = SOURCE.read_text(encoding="utf-8")
    body = render_markdown(markdown, ROOT)
    body = body.replace('<h2>References</h2>', '<h2 class="refs-break">References</h2>')
    document = wrap_document(body, "Project Report").replace(
        "</style>", CSS + "</style>"
    )
    print_pdf(document, TARGET)
    print(f"wrote {TARGET} ({TARGET.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())