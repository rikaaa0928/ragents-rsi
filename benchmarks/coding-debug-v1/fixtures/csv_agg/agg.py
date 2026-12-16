from __future__ import annotations

import json
import sys


def summarize_csv(csv_text: str) -> dict[str, float]:
    """Aggregate `category,amount` CSV rows into sorted totals by category."""
    lines = csv_text.strip().split("\n")
    totals: dict[str, float] = {}
    for line in lines[1:]:
        # BUG 1: naive split(",") breaks quoted fields and blank lines
        parts = line.split(",")
        cat = parts[0]
        # BUG 2: fails on whitespace or empty amount, doesn't round float noise
        totals[cat] = totals.get(cat, 0.0) + float(parts[1])
    return totals


def main() -> None:
    raw = open(sys.argv[1], encoding="utf-8").read()
    print(json.dumps(summarize_csv(raw)))


if __name__ == "__main__":
    main()
