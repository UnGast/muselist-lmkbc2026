#!/usr/bin/env python3
"""Reconstruct capacity candidates from independently recalled digit fragments."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, read_jsonl, write_jsonl

HEAD = re.compile(r"^\s*D=([4-6]);H=(\d{2})\s*$")
TAIL = re.compile(r"^\s*D=([4-6]);T=(\d{3})\s*$")
GROUP = re.compile(r"^\s*G=(\d{1,3})\|(\d{3})\s*$")


def parse(row: dict) -> tuple[str, str | None]:
    text = raw_content(row).strip().splitlines()[-1] if raw_content(row).strip() else ""
    variant = row["variant"]
    match = {"leading": HEAD, "trailing": TAIL, "grouped": GROUP}[variant].fullmatch(text)
    if not match:
        return variant, None
    if variant == "grouped":
        value = "".join(match.groups())
        return variant, value if 1000 <= int(value) <= 150000 else None
    return variant, "|".join(match.groups())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("responses", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)
    base_rows = [r for r in read_jsonl(a.base) if r.get("Relation") == "hasCapacity"]
    subjects = [r["SubjectEntity"] for r in base_rows]
    base = {r["SubjectEntity"]: canonical_objects(r) for r in base_rows}
    fragments: dict[str, dict[str, str]] = defaultdict(dict)
    raw_audit = []
    for row in read_jsonl(a.responses):
        variant, parsed = parse(row)
        fragments[row["SubjectEntity"]][variant] = parsed or ""
        raw_audit.append({"SubjectEntity": row["SubjectEntity"], "variant": variant,
                          "raw": raw_content(row), "parsed": parsed})
    policies = {"head_tail": [], "grouped": [], "consensus2": []}
    audit = []
    for subject in subjects:
        f = fragments.get(subject, {})
        head = f.get("leading", "").split("|") if f.get("leading") else []
        tail = f.get("trailing", "").split("|") if f.get("trailing") else []
        reconstructed = ""
        if len(head) == 2 and len(tail) == 2 and head[0] == tail[0]:
            digits, first2, last3 = int(head[0]), head[1], tail[1]
            if digits == 4 and first2[-1] == last3[0]: reconstructed = first2[0] + last3
            elif digits == 5: reconstructed = first2 + last3
            # Six digits cannot be uniquely reconstructed from only two leading digits.
        grouped = f.get("grouped", "")
        votes = Counter(v for v in (reconstructed, grouped) if v)
        consensus = next((v for v, n in votes.items() if n >= 2), "")
        chosen = {"head_tail": reconstructed, "grouped": grouped, "consensus2": consensus}
        for name, value in chosen.items():
            policies[name].append({"SubjectEntity": subject, "Relation": "hasCapacity",
                                   "ObjectEntities": [value] if value else base.get(subject, [])})
        audit.append({"SubjectEntity": subject, "base": base.get(subject, []), "fragments": f,
                      "head_tail": reconstructed, "grouped": grouped, "consensus2": consensus})
    gold_rows = list(read_jsonl(a.gold)); report = {"subjects": len(subjects), "policies": {}}
    for name, rows in policies.items():
        path = a.output_dir / f"{name}.predictions.jsonl"; write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold_rows)["hasCapacity"]
        changes = sum(set(canonical_objects(r)) != set(base[r["SubjectEntity"]]) for r in rows)
        report["policies"][name] = {"score": score, "changes": changes, "predictions": str(path)}
    report["base"] = evaluate_matching_predictions(base_rows, gold_rows)["hasCapacity"]
    write_jsonl(a.output_dir / "audit.jsonl", audit); write_jsonl(a.output_dir / "raw_audit.jsonl", raw_audit)
    (a.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
