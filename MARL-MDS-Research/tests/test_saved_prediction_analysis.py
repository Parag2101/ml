import hashlib
import json
import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from evaluation.analyze_saved_predictions import analyze


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def _record(example_id, split, source):
    return {
        "example_id": example_id,
        "cluster_id": f"cluster-{example_id}",
        "cluster_ground_truth": True,
        "split": split,
        "documents": [
            {"document_id": f"{example_id}-doc-a", "text": source},
            {"document_id": f"{example_id}-doc-b", "text": source + " Additional facts."},
        ],
        "reference_summary": "City budget funds public transport.",
    }


def _verified_manifest(tmp_path):
    source = tmp_path / "upstream.txt"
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
    return manifest


def test_saved_prediction_analyzer_computes_paired_metrics_only_when_gates_pass(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    records = [
        _record("t1", "train", "Train article text."),
        _record("v1", "validation", "Validation article text."),
    ]
    _write_rows(train, [records[0]])
    _write_rows(validation, [records[1]])
    test_rows = [
        _record("x1", "test", "City council funds transport."),
        _record("x2", "test", "Public transit receives a budget."),
    ]
    _write_rows(test, test_rows)
    prediction_paths = []
    for model, predictions in (
        ("Model-A", ["City budget funds public transport.", "Public transit gets funds."]),
        ("Model-B", ["City budget funds public transport.", "Public transit receives budget."]),
    ):
        path = tmp_path / f"{model}.jsonl"
        _write_rows(path, [
            {
                "status": "ok",
                "model": model,
                "example_id": row["example_id"],
                "reference": row["reference_summary"],
                "prediction": prediction,
                "latency_seconds": 0.5,
            }
            for row, prediction in zip(test_rows, predictions)
        ])
        prediction_paths.append(path)

    report = analyze(
        prediction_paths,
        train_path=train,
        validation_path=validation,
        test_path=test,
        manifest_path=_verified_manifest(tmp_path),
        output_path=tmp_path / "metrics.json",
        resamples=100,
        seed=7,
    )

    assert report["status"] == "measured"
    assert report["evaluation_scope"] == "full_test"
    assert report["models"]["Model-A"]["metrics"]["rouge1_f1"] is not None
    assert report["models"]["Model-A"]["metrics"]["distinct_2"] is not None
    assert report["models"]["Model-A"]["efficiency"]["throughput_examples_per_second"] == 2.0
    assert report["paired_comparisons"][0]["n_paired"] == 2
    assert "holm_adjusted_p_value" in report["paired_comparisons"][0]
    assert report["metric_versions"]["nli_factuality"]["status"] == "N/A"
    assert report["models"]["Model-A"]["metrics"]["bertscore"]["status"] == "Not Run"
    assert report["models"]["Model-A"]["metrics"]["bertscore"]["f1"] is None
    assert report["human_evaluation"]["status"] == "Not Run"
    assert report["execution_environment"]["execution_mode"] in {"CPU-only", "GPU"}
    assert report["metric_execution"]["device"] == "CPU"
    assert report["metric_execution"]["inference_device"] in {"cpu", "cuda"}
    assert report["models"]["Model-A"]["efficiency"]["parameter_count_status"] == "Not Run"
    assert (tmp_path / "metrics.json").is_file()


def test_saved_prediction_analyzer_blocks_metrics_without_provenance(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    _write_rows(train, [_record("t1", "train", "Train article.")])
    _write_rows(validation, [_record("v1", "validation", "Validation article.")])
    test_row = _record("x1", "test", "Test article.")
    _write_rows(test, [test_row])
    prediction = tmp_path / "predictions.jsonl"
    _write_rows(prediction, [{
        "status": "ok",
        "model": "Pilot",
        "example_id": "x1",
        "reference": test_row["reference_summary"],
        "prediction": "City budget funds public transport.",
    }])
    manifest = tmp_path / "unverified.json"
    manifest.write_text(json.dumps({
        "strict_group_disjoint": True,
        "source": "unverified fixture",
        "cluster_id": "fixture",
    }), encoding="utf-8")

    report = analyze(
        [prediction],
        train_path=train,
        validation_path=validation,
        test_path=test,
        manifest_path=manifest,
        output_path=tmp_path / "blocked.json",
        resamples=100,
    )

    assert report["status"] == "Not Run"
    assert report["models"]["Pilot"]["status"] == "Not Run"
    assert report["models"]["Pilot"]["metrics"]["rouge1_f1"]["status"] == "Not Run"
    assert report["paired_comparisons"][0]["status"] == "Not Run"


def test_saved_prediction_analyzer_accepts_csv_input(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    _write_rows(train, [_record("t1", "train", "Train article.")])
    _write_rows(validation, [_record("v1", "validation", "Validation article.")])
    test_row = _record("x1", "test", "City council funds transport.")
    test_row_2 = _record("x2", "test", "Transit budget expands.")
    _write_rows(test, [test_row, test_row_2])
    prediction_csv = tmp_path / "model.csv"
    with prediction_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "status", "model", "example_id", "reference", "prediction",
            "latency_seconds",
        ])
        writer.writeheader()
        writer.writerow({
            "status": "ok",
            "model": "CSV-Model",
            "example_id": "x1",
            "reference": test_row["reference_summary"],
            "prediction": "City budget funds public transport.",
            "latency_seconds": "0.5",
        })

    report = analyze(
        [prediction_csv],
        train_path=train,
        validation_path=validation,
        test_path=test,
        manifest_path=_verified_manifest(tmp_path),
        output_path=tmp_path / "csv_metrics.json",
        resamples=100,
    )

    assert report["status"] == "pilot-only"
    assert report["evaluation_scope"] == "pilot-only"
    assert report["models"]["CSV-Model"]["status"] == "pilot-only"
    assert report["models"]["CSV-Model"]["covers_full_test_split"] is False
    assert report["models"]["CSV-Model"]["examples"] == 1
    assert report["models"]["CSV-Model"]["status"] == "pilot-only"
    assert report["models"]["CSV-Model"]["efficiency"]["latency_seconds_mean"] == 0.5
    assert report["paired_comparisons"][0]["status"] == "Not Run"
