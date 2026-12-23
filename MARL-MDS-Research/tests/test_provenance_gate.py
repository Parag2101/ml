import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from training.provenance import inspect_dataset_provenance


def _manifest(source_file, digest):
    return {
        "source": "test dataset",
        "source_files": {
            source_file.name: {"bytes": source_file.stat().st_size, "sha256": digest}
        },
        "provenance": {
            "source_files_available": True,
            "source_file_hashes_recorded": True,
            "source_file_hashes_verified": True,
            "source_provenance_verified": True,
            "license_verified": True,
            "cluster_structure_verified": True,
            "cluster_gold_verified": True,
        },
    }


def test_provenance_gate_requires_matching_source_hash_and_cluster_evidence(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("verified source", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest_path.write_text(
        json.dumps(_manifest(source, digest)), encoding="utf-8"
    )

    result = inspect_dataset_provenance(manifest_path, require_clusters=True)

    assert result["verified"] is True
    assert result["source_file_hashes_match"] is True


def test_provenance_gate_blocks_checksum_mismatch(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("changed source", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(_manifest(source, "0" * 64)), encoding="utf-8"
    )

    result = inspect_dataset_provenance(manifest_path, require_clusters=True)

    assert result["verified"] is False
    assert result["source_file_hashes_match"] is False
    assert any("SHA-256 mismatch" in blocker for blocker in result["blockers"])


def test_non_mds_mode_does_not_require_cluster_flags(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("single document source", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = _manifest(source, digest)
    manifest["provenance"]["cluster_structure_verified"] = False
    manifest["provenance"]["cluster_gold_verified"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = inspect_dataset_provenance(manifest_path, require_clusters=False)

    assert result["verified"] is True


def test_mds_gate_requires_explicit_event_and_gold_verification(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("source fixture", encoding="utf-8")
    manifest_path = tmp_path / "dataset_manifest.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = _manifest(source, digest)
    manifest["provenance"]["cluster_gold_verified"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = inspect_dataset_provenance(manifest_path, require_clusters=True)

    assert result["verified"] is False
    assert "Cluster-level gold-summary linkage is not verified." in result["blockers"]


def test_checked_in_multinews_manifest_remains_provenance_blocked():
    manifest_path = Path(__file__).parents[1] / "data" / "multinews" / "dataset_manifest.json"

    result = inspect_dataset_provenance(manifest_path, require_clusters=True)

    assert result["verified"] is False
    assert result["status"] == "unverified"
    assert any("Upstream source files are unavailable." in blocker
               for blocker in result["blockers"])
