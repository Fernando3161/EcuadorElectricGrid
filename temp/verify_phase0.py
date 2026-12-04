"""Focused, non-mutating checks for issue #7 Phase 0 integration."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifacts import ArtifactValidationError, load_manifest, validate_artifact


EXPECTED_RENEWABLE_BYTES = 3_149_381
EXPECTED_RENEWABLE_SHA256 = (
    "c7b8e9f768f4846f7e13e05a3122663ca6336b1eb32aa183246c55820904b14a"
)
NOTEBOOK_STAGES = {
    "notebooks/04_build_and_validate_2022_topology.ipynb": "04_topology",
    "notebooks/05_assemble_and_smoke_test_2022_network.ipynb": "05_assembly",
    "notebooks/08_future_masterplan_screening.ipynb": "08_scenario",
}


def notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        if isinstance(cell.get("source", []), list)
        else cell.get("source", "")
        for cell in notebook["cells"]
    )


def verify_manifest() -> None:
    manifest = load_manifest(ROOT / "config/artifacts.yaml")
    artifacts = {artifact["id"]: artifact for artifact in manifest["artifacts"]}
    generated_ids = (
        "demand_profiles_2022_mw",
        "hydro_availability_2022",
        "renewable_availability_2022",
    )
    for artifact_id in generated_ids:
        assert artifacts[artifact_id]["validation"]["normalize_newlines"] == "lf"

    renewable = artifacts["renewable_availability_2022"]
    assert renewable["bytes"] == EXPECTED_RENEWABLE_BYTES
    assert renewable["sha256"] == EXPECTED_RENEWABLE_SHA256


def verify_notebooks() -> None:
    for relative_path, stage in NOTEBOOK_STAGES.items():
        source = notebook_source(ROOT / relative_path)
        expected = f"run_preflight('{stage}', root=ROOT, offline=False)"
        rejected = f"run_preflight('{stage}', root=ROOT, offline=True)"
        assert expected in source, f"missing online preflight in {relative_path}"
        assert rejected not in source, f"offline preflight remains in {relative_path}"


def verify_newline_validation() -> None:
    canonical = b"column_a,column_b\n1,2\n"
    artifact = {
        "bytes": len(canonical),
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "validation": {"kind": "checksum_only", "normalize_newlines": "lf"},
    }
    with tempfile.TemporaryDirectory() as temporary_directory:
        candidate = Path(temporary_directory) / "candidate.csv"
        candidate.write_bytes(canonical.replace(b"\n", b"\r\n"))
        assert validate_artifact(candidate, artifact) == (
            len(canonical),
            artifact["sha256"],
        )

        candidate.write_bytes(b"column_a,column_b\r\n1,3\r\n")
        try:
            validate_artifact(candidate, artifact)
        except ArtifactValidationError:
            pass
        else:
            raise AssertionError("newline normalization masked a content change")


def main() -> None:
    verify_manifest()
    verify_notebooks()
    verify_newline_validation()
    print("phase0_verification=PASS")
    print("manifest_normalization=PASS")
    print("renewable_reference_withheld=PASS")
    print("notebook_preflight_integration=PASS")
    print("content_change_rejection=PASS")


if __name__ == "__main__":
    main()
