import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from evaluation.ablation.run_ablation import main


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _record(example_id, split):
    return {
        "example_id": example_id,
        "cluster_id": f"cluster-{example_id}",
        "cluster_ground_truth": True,
        "split": split,
        "documents": [
            {
                "document_id": f"{example_id}-1",
                "text": f"{example_id} City council budget funds transit.",
            },
            {
                "document_id": f"{example_id}-2",
                "text": f"{example_id} Public transportation receives funding.",
            },
        ],
        "reference_summary": "City budget funds public transport.",
    }


def test_saved_prediction_metrics_do_not_claim_ablation_execution(tmp_path, monkeypatch):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    train_row = _record("train-1", "train")
    validation_row = _record("validation-1", "validation")
    test_rows = [_record("test-1", "test"), _record("test-2", "test")]
    _write_rows(train, [train_row])
    _write_rows(validation, [validation_row])
    _write_rows(test, test_rows)

    source = tmp_path / "source.txt"
    source.write_text("verified source fixture", encoding="utf-8")
    manifest = tmp_path / "dataset_manifest.json"
    manifest.write_text(json.dumps({
        "source": "test fixture",
        "strict_group_disjoint": True,
        "source_files": {
            source.name: {
                "bytes": source.stat().st_size,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        },
        "provenance": {
            "source_files_available": True,
            "source_file_hashes_verified": True,
            "source_provenance_verified": True,
            "license_verified": True,
            "cluster_structure_verified": True,
            "cluster_gold_verified": True,
        },
    }), encoding="utf-8")

    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    _write_rows(predictions_dir / "A0.jsonl", [
        {
            "status": "ok",
            "example_id": row["example_id"],
            "reference": row["reference_summary"],
            "prediction": "City budget funds public transport.",
        }
        for row in test_rows
    ])
    output = tmp_path / "ablation_report.json"
    monkeypatch.setattr(sys, "argv", [
        "run_ablation.py",
        "--output", str(output),
        "--predictions-dir", str(predictions_dir),
        "--train", str(train),
        "--validation", str(validation),
        "--test", str(test),
        "--manifest", str(manifest),
    ])

    assert main() == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    a0 = next(entry for entry in report["configurations"] if entry["id"] == "A0")
    a1 = next(entry for entry in report["configurations"] if entry["id"] == "A1")

    assert report["status"] == "Not Run"
    assert report["experiment_executed"] is False
    assert a0["status"] == "Not Run"
    assert a0["prediction_analysis_status"] == "measured"
    assert a1["status"] == "Not Run"
    assert a1["prediction_analysis_status"] == "Not Run"
