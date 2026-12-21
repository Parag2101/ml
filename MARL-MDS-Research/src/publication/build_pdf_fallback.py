"""Render the generated Markdown manuscript to PDF with local Microsoft Edge."""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "paper" / "manuscript"
HTML_PATH = MANUSCRIPT / "main.html"
PDF_PATH = ROOT / "MARL-MDS_manuscript.pdf"
REPORT_PATH = MANUSCRIPT / "pdf_build_report.json"
EDGE_PATH = Path(
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
)


def _inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def markdown_to_html(markdown_text: str) -> str:
    lines = markdown_text.splitlines()
    output = []
    paragraph = []
    list_tag = None

    def flush_paragraph() -> None:
        if paragraph:
            output.append(f"<p>{_inline(' '.join(paragraph))}</p>")
            paragraph.clear()

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            output.append(f"</{list_tag}>")
            list_tag = None

    index = 0
    while index < len(lines):
        raw_line = lines[index]
        stripped = raw_line.strip()
        if not stripped:
            flush_paragraph()
            close_list()
            index += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading:
            flush_paragraph()
            close_list()
            level = len(heading.group(1))
            output.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            index += 1
            continue
        image = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image:
            flush_paragraph()
            close_list()
            alt, source = image.groups()
            output.append(
                f'<figure><img src="{html.escape(source, quote=True)}" '
                f'alt="{html.escape(alt, quote=True)}"><figcaption>'
                f"{_inline(alt)}</figcaption></figure>"
            )
            index += 1
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            close_list()
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [
                    cell.strip()
                    for cell in lines[index].strip().strip("|").split("|")
                ]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            if rows:
                output.append("<table><thead><tr>")
                output.extend(f"<th>{_inline(cell)}</th>" for cell in rows[0])
                output.append("</tr></thead><tbody>")
                for row in rows[1:]:
                    output.append("<tr>")
                    output.extend(f"<td>{_inline(cell)}</td>" for cell in row)
                    output.append("</tr>")
                output.append("</tbody></table>")
            continue
        item = re.match(r"^\s*(-|\*|\d+\.)\s+(.+)$", raw_line)
        if item:
            flush_paragraph()
            tag = "ol" if item.group(1).endswith(".") else "ul"
            if list_tag != tag:
                close_list()
                list_tag = tag
                output.append(f"<{tag}>")
            output.append(f"<li>{_inline(item.group(2))}</li>")
        elif list_tag and raw_line[:1].isspace():
            output.append(f"<p class=\"continuation\">{_inline(stripped)}</p>")
        else:
            close_list()
            paragraph.append(stripped)
        index += 1

    flush_paragraph()
    close_list()
    return "\n".join(output)


def _citation_keys(markdown_text: str) -> set[str]:
    keys: set[str] = set()
    for group in re.findall(
        r"\[([A-Za-z]+\d{4}(?:\s*,\s*[A-Za-z]+\d{4})*)\]", markdown_text
    ):
        keys.update(key.strip() for key in group.split(","))
    return keys


def _reference_list(bib_path: Path) -> tuple[str, set[str]]:
    text = bib_path.read_text(encoding="utf-8")
    entries = re.findall(r"@[\w-]+\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", text, re.S)
    rendered = ["<h1>References</h1>"]
    keys = set()
    for key, body in entries:
        keys.add(key)
        rendered.append(
            f"<section class=\"reference\"><h3>{html.escape(key)}</h3>"
            f"<pre>{html.escape(body.strip())}</pre></section>"
        )
    return "\n".join(rendered), keys


def _missing_images(html_text: str) -> list[str]:
    missing = []
    for source in re.findall(r'<img\s+src="([^"]+)"', html_text):
        image_path = (HTML_PATH.parent / source.replace("/", os.sep)).resolve()
        if not image_path.is_file():
            missing.append(source)
    return missing


def build() -> dict:
    if not EDGE_PATH.is_file():
        raise FileNotFoundError(f"Microsoft Edge renderer is unavailable: {EDGE_PATH}")
    markdown_path = MANUSCRIPT / "all_sections.md"
    markdown_text = markdown_path.read_text(encoding="utf-8")
    body = markdown_to_html(markdown_text)
    reference_html, bib_keys = _reference_list(MANUSCRIPT / "references.bib")
    citation_keys = _citation_keys(markdown_text)
    missing_citations = sorted(citation_keys - bib_keys)
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>MARL-MDS manuscript</title>
<style>
@page {{ size: A4; margin: 18mm; }}
body {{ font: 10.5pt/1.45 Georgia, 'Times New Roman', serif; color: #111; }}
h1 {{ font-size: 19pt; margin-top: 1.4em; page-break-after: avoid; }}
h2 {{ font-size: 15pt; margin-top: 1.2em; page-break-after: avoid; }}
h3 {{ font-size: 12pt; page-break-after: avoid; }}
p {{ text-align: justify; orphans: 3; widows: 3; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed;
         font-size: 9pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #888; padding: 4px; overflow-wrap: anywhere; }}
figure {{ margin: 1em auto; text-align: center; page-break-inside: avoid; }}
img {{ max-width: 92%; max-height: 225mm; object-fit: contain; }}
figcaption {{ font-size: 9pt; }}
li {{ margin: 0.25em 0; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; font-size: 8pt; }}
.reference {{ page-break-inside: avoid; }}
code {{ font-size: 9pt; }}
</style></head><body>{body}{reference_html}</body></html>"""
    HTML_PATH.write_text(document, encoding="utf-8")
    missing_images = _missing_images(document)
    if missing_images:
        raise FileNotFoundError(f"Manuscript images are missing: {missing_images}")
    if missing_citations:
        raise ValueError(f"Unresolved citation keys: {missing_citations}")

    handle, temporary_pdf = tempfile.mkstemp(
        prefix="marl_mds_", suffix=".pdf", dir=str(ROOT)
    )
    os.close(handle)
    try:
        with tempfile.TemporaryDirectory(prefix="marl_mds_edge_") as profile_dir:
            command = [
                str(EDGE_PATH),
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={profile_dir}",
                "--print-to-pdf-no-header",
                f"--print-to-pdf={temporary_pdf}",
                HTML_PATH.as_uri(),
            ]
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
        if process.returncode != 0:
            raise RuntimeError(
                f"Edge PDF rendering failed ({process.returncode}): "
                f"{process.stderr.strip()}"
            )
        pdf_bytes = Path(temporary_pdf).read_bytes()
        if not pdf_bytes.startswith(b"%PDF-"):
            raise ValueError("Rendered output does not have a PDF signature.")
        page_count = len(re.findall(rb"/Type\s*/Page\b", pdf_bytes))
        if page_count < 1:
            raise ValueError("Could not verify at least one PDF page.")
        os.replace(temporary_pdf, PDF_PATH)
    finally:
        if os.path.exists(temporary_pdf):
            os.unlink(temporary_pdf)

    report = {
        "output_pdf": str(PDF_PATH),
        "html_source": str(HTML_PATH),
        "renderer": str(EDGE_PATH),
        "method": "Markdown-to-HTML rendered with headless Chromium",
        "tex_compiler_available": False,
        "latexmk_command": "latexmk -pdf -interaction=nonstopmode main.tex (Not Run: unavailable)",
        "pages": page_count,
        "pdf_signature": "PASS",
        "broken_images": missing_images,
        "unresolved_citations": missing_citations,
        "render_exit_code": process.returncode,
        "render_stdout": process.stdout.strip(),
        "render_stderr": process.stderr.strip(),
        "warnings": (
            ["LaTeX toolchain unavailable; documented local HTML/PDF fallback used."]
            if not shutil.which("latexmk") else []
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
