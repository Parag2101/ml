import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from prepare_verified_mds import prepare


def _write_source(source_dir, name, source_rows, target_rows):
    (source_dir / f"{name}.src.cleaned").write_text(
        "\n".join(source_rows) + "\n", encoding="utf-8"
    )
    (source_dir / f"{name}.tgt").write_text(
        "\n".join(target_rows) + "\n", encoding="utf-8"
    )


def test_prepare_logs_each_excluded_source_row_and_reason(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_source(
        source_dir,
        "train",
        [
            "only one source document",
            "two source documents|||||another train source document",
            "train cluster alpha document|||||train cluster beta document|||||train cluster alpha document",
            "train cluster alpha document|||||train cluster beta document|||||train cluster alpha document",
        ],
        [
            "one-document summary",
            "",
            "train reference summary",
            "duplicate cluster reference summary",
        ],
    )
    _write_source(
        source_dir,
        "val",
        ["validation source alpha|||||validation source beta|||||"],
        ["validation reference summary"],
    )
    _write_source(
        source_dir,
        "test",
        ["test source alpha|||||test source beta"],
        ["test reference summary"],
    )

    manifest = prepare(source_dir, tmp_path / "output", seed=13, near_threshold=0.9)
    exclusions = [
        json.loads(line)
        for line in (tmp_path / "output" / "excluded_rows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    excluded_source_rows = [item for item in exclusions if item["kind"] == "row"]

    assert manifest["counts"]["source_rows"] == 6
    assert manifest["counts"]["excluded_source_rows"] == 3
    assert manifest["counts"]["excluded_row_reasons"] == {
        "exact_duplicate_cluster": 1,
        "not_multi_document": 1,
        "missing_reference_summary": 1,
    }
    assert {item["source_example_id"] for item in excluded_source_rows} == {
        "mn-train-000000",
        "mn-train-000001",
        "mn-train-000003",
    }
    assert manifest["counts"]["excluded_documents"] == 3
    assert manifest["counts"]["excluded_document_reasons"] == {
        "empty_document": 1,
        "exact_duplicate_document": 2,
    }
    assert any(
        item["reason"] == "exact_duplicate_document"
        for item in exclusions
        if item["kind"] == "document"
    )
    assert sum(manifest["counts"][split] for split in (
        "train", "validation", "test"
    )) == 3


def test_prepare_refuses_to_overwrite_existing_evidence(tmp_path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _write_source(source_dir, "train", ["a|||||b"], ["summary"])
    _write_source(source_dir, "val", ["c|||||d"], ["summary"])
    _write_source(source_dir, "test", ["e|||||f"], ["summary"])
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "train.jsonl").write_text("preserve me\n", encoding="utf-8")

    try:
        prepare(source_dir, output_dir, seed=13, near_threshold=0.9)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing prepared evidence should not be overwritten")

    assert (output_dir / "train.jsonl").read_text(encoding="utf-8") == "preserve me\n"
