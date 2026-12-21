import csv
import sys
from pathlib import Path
import zipfile

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from publication.build_publication import (
    _markdown_to_latex, section_files, table_rows,
)


def test_evidence_values_are_explicit():
    sections = section_files()
    assert "NewsSumm is the roadmap-primary dataset" in sections["abstract.md"]
    assert "41,417/5,240/5,262" in sections["abstract.md"]
    assert "pilot-only" in sections["results.md"]
    assert "Source provenance / license" in sections["results.md"]


def test_required_manuscript_sections_exist():
    sections = section_files()
    assert "abstract.md" in sections
    assert "limitations.md" in sections
    assert "declarations.md" in sections
    major_headings = {
        line for content in sections.values()
        for line in content.splitlines()
        if line.startswith("# ") and not line.startswith("# Abstract")
    }
    assert len(major_headings) == 10


def test_all_23_table_statuses_are_recorded():
    rows = table_rows()
    assert [row["number"] for row in rows] == list(range(1, 24))


def test_published_artifacts_exist_after_builder():
    root = Path(__file__).parents[1]
    assert (root / "paper" / "manuscript" / "main.tex").is_file()
    assert (root / "paper" / "manuscript" / "manuscript.docx").is_file()
    assert (root / "paper" / "manuscript" / "references.bib").is_file()
    assert (root / "paper" / "tables" / "manuscript_tables.csv").is_file()

    with zipfile.ZipFile(root / "paper" / "manuscript" / "manuscript.docx") as archive:
        assert "word/document.xml" in archive.namelist()
        document_xml = archive.read("word/document.xml").decode("utf-8")
        assert "<w:tbl>" in document_xml


def test_docx_and_latex_status_are_not_misrepresented():
    root = Path(__file__).parents[1]
    checklist = (root / "paper" / "documentation" / "manuscript_checklist.md").read_text(
        encoding="utf-8"
    )
    assert "[ ] LaTeX compiler validation completed" in checklist


def test_latex_conversion_keeps_tables_citations_and_math():
    converted = _markdown_to_latex(
        "# Results\n\n| Item | Value |\n|---|---:|\n| Score | 10% |\n\n"
        "Prior work [Lewis2020] and [Beltagy2020, Zaheer2020] use \\(x_1\\).\n\n"
        "\\[\nx_1 = 1\n\\]"
    )
    assert r"\begin{tabular}" in converted
    assert r"\textbf{Item}" in converted
    assert r"\textbackslash{}%" not in converted
    assert r"\cite{Lewis2020}" in converted
    assert r"\cite{Beltagy2020,Zaheer2020}" in converted
    assert r"\(x_1\)" in converted
    assert r"\[" in converted and "x_1 = 1" in converted and r"\]" in converted


def test_latex_conversion_keeps_wrapped_list_text_in_the_list():
    converted = _markdown_to_latex(
        "# Results\n\n- First item\n  continuation text\n\n1. Second item"
    )

    assert r"\begin{itemize}" in converted
    assert r"\item First item" in converted
    assert "continuation text" in converted
    assert r"\begin{enumerate}" in converted
    assert r"\item Second item" in converted
