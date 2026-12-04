"""Collect non-secret Phase 1 platform, environment, and artifact evidence."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import locale
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1] if len(SCRIPT_PATH.parents) > 1 else Path.cwd()
ARTIFACTS = (
    "data/processed/demand/demand_profiles_2022_mw.csv",
    "data/processed/generation/hydro_availability_2022.csv",
    "data/processed/generation/renewable_availability_2022.csv",
)
PACKAGES = (
    "anyio",
    "typing_extensions",
    "numpy",
    "pandas",
    "xarray",
    "geopandas",
    "pypsa",
    "scipy",
    "linopy",
    "highspy",
    "nbclient",
    "nbformat",
)


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def command(*args: str) -> dict[str, object]:
    completed = subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return {
        "args": list(args),
        "returncode": completed.returncode,
        "output": completed.stdout.strip(),
    }


def git_value(*args: str) -> str | None:
    result = command("git", *args)
    return str(result["output"]) if result["returncode"] == 0 else None


def timezone_name() -> str:
    if os.name == "nt":
        return time.tzname[0]
    timezone_file = Path("/etc/timezone")
    if timezone_file.is_file():
        return timezone_file.read_text(encoding="utf-8").strip()
    return time.tzname[0]


def artifact_record(relative: str) -> dict[str, object]:
    path = ROOT / relative
    if not path.is_file():
        return {"path": relative, "exists": False}
    raw = path.read_bytes()
    canonical = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    table = pd.read_csv(path, index_col=0)
    return {
        "path": relative,
        "exists": True,
        "raw_bytes": len(raw),
        "raw_sha256": digest(raw),
        "lf_canonical_bytes": len(canonical),
        "lf_canonical_sha256": digest(canonical),
        "rows": int(table.shape[0]),
        "data_columns": int(table.shape[1]),
        "column_names_sha256": digest(
            "\n".join(str(column) for column in table.columns).encode("utf-8")
        ),
        "index_first": str(table.index[0]),
        "index_last": str(table.index[-1]),
        "missing_values": int(table.isna().sum().sum()),
    }


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def environment_manager_record() -> dict[str, object]:
    """Capture the active Conda-compatible manager and its resolved package set."""

    for manager in ("micromamba", "conda"):
        executable = shutil.which(manager)
        if executable is None:
            continue
        prefix_args = ("--prefix", sys.prefix)
        explicit_args = ("list", *prefix_args, "--explicit")
        if manager == "conda":
            explicit_args += ("--sha256",)
        package_list = command(executable, "list", *prefix_args, "--json")
        parsed_packages: object = package_list["output"]
        if package_list["returncode"] == 0:
            try:
                parsed_packages = json.loads(str(package_list["output"]))
            except json.JSONDecodeError:
                pass
        return {
            "name": manager,
            "executable": executable,
            "version": command(executable, "--version"),
            "resolved_packages_returncode": package_list["returncode"],
            "resolved_packages": parsed_packages,
            "explicit_package_list": command(executable, *explicit_args),
        }
    return {"name": None, "error": "no Conda-compatible manager found on PATH"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=ROOT)
    return parser


def main() -> int:
    global ROOT
    args = build_parser().parse_args()
    ROOT = args.repository.resolve()
    specification = ROOT / "config/environment_ec.yaml"
    record = {
        "label": args.label,
        "collected_utc": datetime.now(UTC).isoformat(),
        "repository": {
            "commit": git_value("rev-parse", "HEAD"),
            "branch": git_value("branch", "--show-current"),
            "status_porcelain": git_value("status", "--porcelain"),
            "core_autocrlf": git_value("config", "--get", "core.autocrlf"),
            "environment_spec_sha256": digest(specification.read_bytes()),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "timezone": timezone_name(),
            "locale": locale.setlocale(locale.LC_ALL, None),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        },
        "environment_manager": environment_manager_record(),
        "packages": package_versions(),
        "pip_check": command(sys.executable, "-m", "pip", "check"),
        "artifacts": [artifact_record(relative) for relative in ARTIFACTS],
    }
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(destination)
    return 0 if record["pip_check"]["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
