"""Run and preserve the standalone checks required by the Phase 1 baseline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


CHECKS = (
    ("pip-check", (sys.executable, "-m", "pip", "check")),
    ("preflight-00", (sys.executable, "-m", "src.preflight", "--stage", "00_preflight")),
    ("unit-tests", (sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")),
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    repository = args.repository.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for name, command in CHECKS:
        started = datetime.now(UTC)
        completed = subprocess.run(
            command,
            cwd=repository,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        finished = datetime.now(UTC)
        log_name = f"{name}.log"
        (output / log_name).write_text(completed.stdout, encoding="utf-8", newline="\n")
        results.append(
            {
                "name": name,
                "command": list(command),
                "returncode": completed.returncode,
                "status": "success" if completed.returncode == 0 else "failure",
                "started_utc": started.isoformat(),
                "finished_utc": finished.isoformat(),
                "duration_seconds": round((finished - started).total_seconds(), 3),
                "log": log_name,
            }
        )
        print(f"{name}: {results[-1]['status']}", flush=True)
    summary = {
        "status": "success" if all(result["returncode"] == 0 for result in results) else "failure",
        "repository": str(repository),
        "python_executable": sys.executable,
        "checks": results,
    }
    (output / "checks-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0 if summary["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
