#!/usr/bin/env python3
"""Check that the public WinCLIP summary agrees with its archived raw logs.

This is an archive-consistency check. It does not execute WinCLIP or rerun inference.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "pixel_auroc",
    "pixel_f1",
    "pixel_ap",
    "pixel_aupro",
    "image_auroc",
    "image_f1",
    "image_ap",
)
LOGS = {
    "mvtec_ad": ("results/raw/mvtec_accurate_winclip_zs.log", 15),
    "visa": ("results/raw/visa_accurate_winclip_zs.log", 12),
}


def fail(message: str) -> None:
    raise SystemExit(f"Archive verification failed: {message}")


def parse_log(path: Path) -> tuple[list[float], int]:
    mean_values: list[float] | None = None
    category_count = 0

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells:
            continue
        if cells[0] in {"objects", "mean"} or set("".join(cells)) <= {"-", ":"}:
            if cells[0] == "mean":
                try:
                    mean_values = [float(value) for value in cells[1:]]
                except ValueError:
                    fail(f"could not parse mean row in {path.relative_to(ROOT)}")
            continue
        if len(cells) >= 8:
            try:
                [float(value) for value in cells[1:8]]
            except ValueError:
                continue
            category_count += 1

    if mean_values is None or len(mean_values) != len(FIELDS):
        fail(f"missing or malformed mean row in {path.relative_to(ROOT)}")
    return mean_values, category_count


def main() -> None:
    summary_path = ROOT / "results" / "summary.csv"
    if not summary_path.is_file():
        fail("missing results/summary.csv")

    with summary_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != len(LOGS):
        fail(f"expected {len(LOGS)} summary rows, found {len(rows)}")

    indexed = {row["dataset"]: row for row in rows}
    if set(indexed) != set(LOGS):
        fail(f"unexpected dataset rows: {sorted(indexed)}")

    for dataset, (relative_log, expected_categories) in LOGS.items():
        row = indexed[dataset]
        if row.get("shot") != "0":
            fail(f"{dataset}: expected zero-shot summary")
        if row.get("runner") != "Accurate-WinCLIP":
            fail(f"{dataset}: unexpected runner label")
        if row.get("status") != "reference implementation reproduced":
            fail(f"{dataset}: unexpected status label")

        log_path = ROOT / relative_log
        if not log_path.is_file():
            fail(f"missing archived log {relative_log}")

        means, category_count = parse_log(log_path)
        if category_count != expected_categories:
            fail(
                f"{dataset}: expected {expected_categories} category rows, "
                f"found {category_count}"
            )
        if int(row["n_categories"]) != category_count:
            fail(f"{dataset}: summary category count does not match log")

        for field, logged_value in zip(FIELDS, means):
            summary_value = float(row[field])
            if abs(summary_value - logged_value) > 0.051:
                fail(
                    f"{dataset}/{field}: summary={summary_value}, "
                    f"raw-log mean={logged_value}"
                )

    print("WinCLIP public archive consistency: PASS")
    print("Archived reference logs and summary.csv agree for MVTec-AD and VisA.")
    print("This check does not execute the model or rerun inference.")


if __name__ == "__main__":
    main()
