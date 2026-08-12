#!/usr/bin/env python3
"""Compare multiple prediction files compactly by relation."""

from __future__ import annotations

import argparse
from pathlib import Path

from lmkbc_utils import ROOT, evaluate_predictions, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    summaries = [(path, evaluate_predictions(read_jsonl(path), gold)) for path in args.predictions]
    relations = sorted(rel for rel in summaries[0][1] if rel != "*** All Relations ***") + ["*** All Relations ***"]
    print("file                              " + "  ".join(rel[:10].ljust(10) for rel in relations))
    for path, summary in summaries:
        scores = "  ".join(f"{summary[rel]['macro-f1']:.4f}".ljust(10) for rel in relations)
        print(f"{path.name[:32].ljust(32)}  {scores}")


if __name__ == "__main__":
    main()

