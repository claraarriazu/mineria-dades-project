"""Purpose: check an ETR forecast against the original test ID sequence before upload.
Usage: uv run python tests/check_submission.py submissions/FILE.csv [--sha256 EXPECTED]
Author: Codex
Date: 2026-12-14
"""
import argparse
import csv
from hashlib import sha256
import io
import math
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--sha256", help="Digest of the reviewed copy or of a clean rebuild")
    args = parser.parse_args()
    ids = load_test_ids()
    contents = args.forecast.read_bytes()
    check_rows(contents, ids)
    digest = sha256(contents).hexdigest()
    if args.sha256 is not None and digest != args.sha256.lower():
        raise ValueError("File differs from the reviewed copy")
    print(f"PASS {args.forecast.name}  {len(ids)} ordered IDs and valid amounts  sha256={digest}")


def load_test_ids():
    """Read the competition test file in order and require exactly 1,509 distinct, nonempty IDs."""
    with Path("data/raw/test.csv").open(encoding="utf-8", newline="") as stream:
        ids = [row["ID"] for row in csv.DictReader(stream, strict=True)]
    if not all(ids) or len(ids) != 1509 or len(set(ids)) != len(ids):
        raise ValueError("Unexpected test ID list")
    return ids


def check_rows(contents, ids):
    """Given the file bytes and official ID list, reject any schema, alignment or amount error."""
    rows = csv.reader(io.StringIO(contents.decode("utf-8"), newline=""), strict=True)
    if next(rows, []) != ["ID", "GASTOFI_TOTAL"]:
        raise ValueError("Unexpected header")
    for line, expected in enumerate(ids, 2):
        fields = next(rows, [])
        if len(fields) != 2:
            raise ValueError(f"Expected two fields on line {line}")
        trip, amount = fields
        if trip != expected:
            raise ValueError(f"Unexpected ID on line {line}")
        if not re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", amount):
            raise ValueError(f"Invalid numeric amount on line {line}")
        euros = float(amount)
        underflow = euros == 0 and re.search(r"[1-9]", amount.lower().partition("e")[0])
        if not math.isfinite(euros) or euros < 0 or underflow:
            raise ValueError(f"Invalid euro value on line {line}")
    if next(rows, None) is not None:
        raise ValueError("Surplus rows")


if __name__ == "__main__":
    main()
