"""Run the issue #7 Phase 1 notebook sequence and retain external evidence."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "notebooks/00_preflight_and_data_inventory.ipynb",
    "notebooks/01_prepare_2022_demand.ipynb",
    "notebooks/02_prepare_2022_generation.ipynb",
    "notebooks/03_prepare_renewable_and_hydro_profiles.ipynb",
    "notebooks/04_build_and_validate_2022_topology.ipynb",
    "notebooks/05_assemble_and_smoke_test_2022_network.ipynb",
    "notebooks/06_run_and_validate_2022_full_year.ipynb",
    "notebooks/06a_diagnose_2022_validation.ipynb",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=-1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output = args.output.resolve()
    executed_dir = output / "executed_notebooks"
    log_dir = output / "notebook_logs"
    executed_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    run_started = utc_now()
    rows: list[dict[str, object]] = []
    overall_status = "success"
    for relative in NOTEBOOKS:
        source = ROOT / relative
        name = source.stem
        destination = executed_dir / f"{name}.executed.ipynb"
        log_path = log_dir / f"{name}.log"
        command = [
            sys.executable,
            "-m",
            "src.notebook_runner",
            str(source),
            "--output",
            str(destination),
            "--working-directory",
            str(ROOT),
            "--timeout",
            str(args.timeout),
        ]
        started = utc_now()
        monotonic_started = time.monotonic()
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        status = "success" if completed.returncode == 0 else "failure"
        row = {
            "notebook": relative,
            "status": status,
            "returncode": completed.returncode,
            "started_utc": started,
            "finished_utc": utc_now(),
            "duration_seconds": round(time.monotonic() - monotonic_started, 3),
            "log": log_path.name,
            "executed_copy": destination.name if destination.exists() else None,
        }
        rows.append(row)
        print(f"{relative}: {status}", flush=True)
        if completed.returncode != 0:
            overall_status = "failure"
            break

    with (output / "notebook_status.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "status": overall_status,
        "repository_root": str(ROOT),
        "python_executable": sys.executable,
        "started_utc": run_started,
        "finished_utc": utc_now(),
        "notebooks": rows,
    }
    (output / "sequence_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0 if overall_status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
