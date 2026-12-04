"""Compare two Phase 1 CSV artifacts at byte, text, and numeric levels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_lf(payload: bytes) -> bytes:
    return payload.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def newline_record(payload: bytes) -> dict[str, object]:
    return {
        "bytes": len(payload),
        "sha256": sha256(payload),
        "crlf_count": payload.count(b"\r\n"),
        "bare_lf_count": payload.count(b"\n") - payload.count(b"\r\n"),
        "bare_cr_count": payload.count(b"\r") - payload.count(b"\r\n"),
        "terminal_lf": payload.endswith(b"\n"),
        "utf8_bom": payload.startswith(b"\xef\xbb\xbf"),
    }


def first_byte_difference(left: bytes, right: bytes) -> int | None:
    for offset, (left_byte, right_byte) in enumerate(zip(left, right, strict=False)):
        if left_byte != right_byte:
            return offset
    return min(len(left), len(right)) if len(left) != len(right) else None


def text_difference(left: bytes, right: bytes) -> dict[str, object]:
    left_lines = left.decode("utf-8").splitlines()
    right_lines = right.decode("utf-8").splitlines()
    differing = [
        line_number
        for line_number, (left_line, right_line) in enumerate(
            zip(left_lines, right_lines, strict=False), start=1
        )
        if left_line != right_line
    ]
    if len(left_lines) != len(right_lines):
        differing.extend(
            range(min(len(left_lines), len(right_lines)) + 1, max(len(left_lines), len(right_lines)) + 1)
        )
    return {
        "left_line_count": len(left_lines),
        "right_line_count": len(right_lines),
        "differing_line_count": len(differing),
        "first_differing_line": differing[0] if differing else None,
        "differing_lines": differing[:100],
    }


def numeric_difference(left_path: Path, right_path: Path) -> dict[str, object]:
    left = pd.read_csv(left_path, index_col=0)
    right = pd.read_csv(right_path, index_col=0)
    left_text = pd.read_csv(left_path, index_col=0, dtype=str, keep_default_na=False)
    right_text = pd.read_csv(right_path, index_col=0, dtype=str, keep_default_na=False)
    index_equal = left.index.equals(right.index)
    columns_equal = left.columns.equals(right.columns)
    record: dict[str, object] = {
        "left_shape": list(left.shape),
        "right_shape": list(right.shape),
        "index_equal": index_equal,
        "columns_equal": columns_equal,
        "left_dtypes": {str(column): str(dtype) for column, dtype in left.dtypes.items()},
        "right_dtypes": {str(column): str(dtype) for column, dtype in right.dtypes.items()},
    }
    if left.shape != right.shape or not index_equal or not columns_equal:
        return record

    left_values = left.to_numpy(dtype=float)
    right_values = right.to_numpy(dtype=float)
    exact_equal = (left_values == right_values) | (np.isnan(left_values) & np.isnan(right_values))
    differing_positions = np.argwhere(~exact_equal)
    text_equal = left_text.to_numpy() == right_text.to_numpy()
    text_differing_positions = np.argwhere(~text_equal)
    absolute = np.abs(left_values - right_values)
    scale = np.maximum(np.maximum(np.abs(left_values), np.abs(right_values)), np.finfo(float).tiny)
    relative = absolute / scale
    per_column = {}
    for column_offset, column in enumerate(left.columns):
        mask = ~exact_equal[:, column_offset]
        if mask.any():
            per_column[str(column)] = {
                "differing_cells": int(mask.sum()),
                "max_absolute_difference": float(np.nanmax(absolute[mask, column_offset])),
                "max_relative_difference": float(np.nanmax(relative[mask, column_offset])),
            }
    samples = []
    for row_offset, column_offset in differing_positions[:100]:
        left_value = float(left_values[row_offset, column_offset])
        right_value = float(right_values[row_offset, column_offset])
        samples.append(
            {
                "row": str(left.index[row_offset]),
                "column": str(left.columns[column_offset]),
                "left": repr(left_value),
                "right": repr(right_value),
                "left_hex": left_value.hex(),
                "right_hex": right_value.hex(),
                "absolute_difference": float(absolute[row_offset, column_offset]),
                "relative_difference": float(relative[row_offset, column_offset]),
            }
        )
    text_per_column = {}
    for column_offset, column in enumerate(left.columns):
        text_mask = ~text_equal[:, column_offset]
        if text_mask.any():
            parsed_mask = ~exact_equal[:, column_offset]
            text_per_column[str(column)] = {
                "textually_differing_cells": int(text_mask.sum()),
                "parsed_equal_cells": int((text_mask & ~parsed_mask).sum()),
                "parsed_differing_cells": int((text_mask & parsed_mask).sum()),
            }
    text_samples = []
    for row_offset, column_offset in text_differing_positions[:100]:
        text_samples.append(
            {
                "row": str(left.index[row_offset]),
                "column": str(left.columns[column_offset]),
                "left_text": str(left_text.iat[row_offset, column_offset]),
                "right_text": str(right_text.iat[row_offset, column_offset]),
                "parsed_equal": bool(exact_equal[row_offset, column_offset]),
            }
        )
    record.update(
        {
            "exactly_equal": len(differing_positions) == 0,
            "differing_cells": int(len(differing_positions)),
            "max_absolute_difference": float(np.nanmax(absolute)) if absolute.size else 0.0,
            "max_relative_difference": float(np.nanmax(relative)) if relative.size else 0.0,
            "per_column": per_column,
            "samples": samples,
            "textually_differing_cells": int(len(text_differing_positions)),
            "textually_differing_but_parsed_equal_cells": int(
                sum(exact_equal[row, column] for row, column in text_differing_positions)
            ),
            "text_per_column": text_per_column,
            "text_samples": text_samples,
        }
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-label", default="left")
    parser.add_argument("--right-label", default="right")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    left_raw = args.left.read_bytes()
    right_raw = args.right.read_bytes()
    left_lf = canonical_lf(left_raw)
    right_lf = canonical_lf(right_raw)
    record = {
        "left_label": args.left_label,
        "right_label": args.right_label,
        "left_path": str(args.left.resolve()),
        "right_path": str(args.right.resolve()),
        "raw": {
            "left": newline_record(left_raw),
            "right": newline_record(right_raw),
            "first_differing_byte": first_byte_difference(left_raw, right_raw),
        },
        "lf_canonical": {
            "left": newline_record(left_lf),
            "right": newline_record(right_lf),
            "first_differing_byte": first_byte_difference(left_lf, right_lf),
            **text_difference(left_lf, right_lf),
        },
        "parsed": numeric_difference(args.left, args.right),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
