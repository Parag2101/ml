import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from evaluation.run_evaluation import evaluate_local_baseline
from evaluation.generate_charts import main as generate_charts
from evaluation.model_loader import MODEL_SPECS, validate_checkpoint


class _Tokenizer:
    def __call__(self, _text, **_kwargs):
        return {"input_ids": [[1, 2]]}

    def decode(self, _tokens, **_kwargs):
        return "A bounded pilot summary."


class _Model:
    def eval(self):
        return self

    def generate(self, **_kwargs):
        return [[1, 2]]


def test_bounded_baseline_inference_is_labeled_pilot_only(tmp_path, monkeypatch):
    test_path = tmp_path / "test.jsonl"
    test_path.write_text(json.dumps({
        "example_id": "pilot-1",
        "reference_summary": "Reference summary.",
        "documents": [{"text": "Source article."}],
    }) + "\n", encoding="utf-8")
    output_dir = tmp_path / "outputs"

    torch_stub = ModuleType("torch")
    torch_stub.inference_mode = nullcontext
    transformers_stub = ModuleType("transformers")
    transformers_stub.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: _Tokenizer()
    )
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)
    monkeypatch.setattr("evaluation.run_evaluation.load_checkpoint",
                        lambda *_args, **_kwargs: _Model())

    spec = SimpleNamespace(
        model_id="Test-Model",
        checkpoint="local-checkpoint",
        hub_revision="revision",
        context_limit=16,
    )
    result = evaluate_local_baseline(spec, test_path, output_dir, limit=1)

    assert result["status"] == "pilot-only"
    assert result["processed"] == 1
    prediction = json.loads(
        (output_dir / "predictions" / "test_model.jsonl").read_text(
            encoding="utf-8"
        )
    )
    assert prediction["model"] == "Test-Model"


def test_required_baseline_matrix_is_seven_models_and_unprobed_by_default():
    assert {spec.model_id for spec in MODEL_SPECS.values()} == {
        "BART",
        "PEGASUS",
        "T5",
        "PRIMERA",
        "LED",
        "BigBird-Pegasus",
        "MARL-MDS",
    }
    assert all(
        validate_checkpoint(spec, probe=False)["status"] == "Not Run"
        for spec in MODEL_SPECS.values()
    )


def test_chart_gate_labels_unavailable_empirical_outputs_not_run(tmp_path, monkeypatch):
    output_dir = tmp_path / "evaluation"
    monkeypatch.setattr(sys, "argv", [
        "generate_charts.py",
        "--output-dir", str(output_dir),
    ])

    assert generate_charts() == 2
    report = json.loads(
        (output_dir / "chart_status.json").read_text(encoding="utf-8")
    )
    assert report["status"] == "Not Run"
    assert report["gate_status"] == "blocked"
    assert report["charts_generated"] == 0
