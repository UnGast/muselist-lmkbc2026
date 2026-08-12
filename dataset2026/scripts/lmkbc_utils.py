#!/usr/bin/env python3
"""Local utilities for LM-KBC 2026 experiments."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import math
import re
import statistics
import string
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
NUMERIC_RELATIONS = {"hasArea", "hasCapacity"}
SET_RELATIONS = {"awardWonBy", "countryLandBordersCountry", "companyTradesAtStockExchange"}
SINGLE_RELATIONS = {"personHasCityOfDeath"}
DEFAULT_RELATION_THRESHOLDS = {
    "awardWonBy": 0.15,
    "companyTradesAtStockExchange": 0.45,
    "countryLandBordersCountry": 0.45,
    "personHasCityOfDeath": 0.55,
    "hasArea": 0.0,
    "hasCapacity": 0.0,
}

NUMERIC_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load_official_evaluator():
    spec = importlib.util.spec_from_file_location("official_evaluate", ROOT / "evaluate.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load official evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical_objects(row: dict[str, Any]) -> list[str]:
    objects: list[str] = []
    for item in row.get("ObjectEntities", []):
        if isinstance(item, list):
            if item:
                objects.append(str(item[0]))
        else:
            objects.append(str(item))
    return objects


def normalize_string(value: str) -> str:
    value = value.strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))
    for punct in string.punctuation:
        value = value.replace(punct, " ")
    return " ".join(value.split())


def parse_float(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def parse_numeric_candidates(raw: Any) -> list[str]:
    """Extract numeric candidates from malformed numeric-model outputs."""
    if raw is None:
        return []
    if not isinstance(raw, str):
        return [str(raw)] if parse_float(raw) is not None else []
    values = []
    for match in NUMERIC_PATTERN.finditer(raw):
        value = match.group(0)
        if parse_float(value) is not None:
            values.append(value)
    return values[:1]


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        value = value.strip()
        if not value:
            continue
        key = normalize_string(value)
        if key in {"none", "null", "n a", "na", "unknown", "empty", "no answer", "no answers"} or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def clean_text_answer(text: str) -> str:
    text = text.strip()
    text = re.sub(r"</?think>", "", text, flags=re.I)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I | re.M)
    return text.strip()


def parse_object_list(raw: Any) -> list[str]:
    """Parse common LLM answer shapes into a flat list of object strings."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return dedupe_preserve_order([str(x[0] if isinstance(x, list) and x else x) for x in raw])
    if not isinstance(raw, str):
        return dedupe_preserve_order([str(raw)])

    text = clean_text_answer(raw)
    if not text:
        return []
    if normalize_string(text) in {"none", "null", "no answer", "no answers", "empty set"}:
        return []

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key in ("ObjectEntities", "answers", "objects", "answer"):
                if key in parsed:
                    return parse_object_list(parsed[key])
        return parse_object_list(parsed)
    except json.JSONDecodeError:
        pass

    try:
        parsed = ast.literal_eval(text)
        return parse_object_list(parsed)
    except (ValueError, SyntaxError):
        pass

    text = re.sub(r"^(answer|answers|objectentities|objects)\s*:\s*", "", text, flags=re.I)
    parts = re.split(r"\s*(?:,|;|\n|\|)\s*", text)
    return dedupe_preserve_order(parts)


def prediction_row(input_row: dict[str, Any], objects: list[str]) -> dict[str, Any]:
    return {
        "SubjectEntity": input_row["SubjectEntity"],
        "Relation": input_row["Relation"],
        "ObjectEntities": dedupe_preserve_order(objects),
    }


def evaluate_predictions(pred_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    ev = load_official_evaluator()
    scores = ev.evaluate_per_sr_pair(pred_rows, gold_rows, ev.RELATION_TYPE)
    macro = ev.macro_average_per_relation(scores)
    micro = ev.micro_average_per_relation(scores)
    stats = ev.prediction_statistics(scores)
    return {rel: {**macro[rel], **micro[rel], **stats[rel]} for rel in macro}


def matching_gold_rows(pred_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = {(row["SubjectEntity"], row["Relation"]) for row in pred_rows}
    return [row for row in gold_rows if (row["SubjectEntity"], row["Relation"]) in keys]


def evaluate_matching_predictions(pred_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return evaluate_predictions(pred_rows, matching_gold_rows(pred_rows, gold_rows))


def format_score_table(summary: dict[str, dict[str, float]]) -> str:
    rels = sorted([rel for rel in summary if rel != "*** All Relations ***"]) + ["*** All Relations ***"]
    headers = ["relation", "macro-f1", "macro-p", "macro-r", "micro-f1", "avg_preds", "empty"]
    rows = [headers]
    for rel in rels:
        row = summary[rel]
        rows.append([
            rel,
            f"{row['macro-f1']:.4f}",
            f"{row['macro-p']:.4f}",
            f"{row['macro-r']:.4f}",
            f"{row['micro-f1']:.4f}",
            f"{row['avg. #preds']:.2f}",
            str(int(row["#empty preds"])),
        ])
    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    return "\n".join("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows)


def aggregate_samples(
    relation: str,
    samples: list[list[str]],
    threshold: float | None = None,
    min_count: int = 1,
) -> list[str]:
    """Relation-aware aggregation for multi-sample model outputs."""
    if not samples:
        return []
    if threshold is None:
        threshold = DEFAULT_RELATION_THRESHOLDS.get(relation, 0.35)

    if relation in NUMERIC_RELATIONS:
        values = [parsed for sample in samples for obj in sample if (parsed := parse_float(obj)) is not None]
        if not values:
            return []
        median = statistics.median(values)
        if math.isclose(median, round(median), rel_tol=0, abs_tol=1e-9):
            return [str(int(round(median)))]
        return [str(median)]

    if relation in SINGLE_RELATIONS:
        votes = [sample[0] if sample else "" for sample in samples]
        winner, count = Counter(normalize_string(v) for v in votes).most_common(1)[0]
        needed = max(min_count, int(len(samples) * threshold + 0.999999))
        if not winner or count < needed:
            return []
        for value in votes:
            if normalize_string(value) == winner:
                return [value]
        return []

    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for sample in samples:
        for value in dedupe_preserve_order(sample):
            key = normalize_string(value)
            counts[key] += 1
            display.setdefault(key, value)

    needed = max(min_count, int(len(samples) * threshold + 0.999999))
    keep = [display[key] for key, count in counts.items() if count >= needed]
    return sorted(keep, key=normalize_string)


def parse_thresholds(raw: str | None) -> dict[str, float]:
    thresholds = dict(DEFAULT_RELATION_THRESHOLDS)
    if not raw:
        return thresholds
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected RELATION=THRESHOLD, got {item!r}")
        relation, value = item.split("=", 1)
        thresholds[relation.strip()] = float(value)
    return thresholds


def load_question_templates(path: str | Path = ROOT / "prompt_templates" / "question_prompts.csv") -> dict[str, str]:
    templates: dict[str, str] = {}
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            relation = row.get("Relation") or row.get("relation")
            template = row.get("PromptTemplate") or row.get("prompt") or row.get("template")
            if relation and template:
                templates[relation] = template
    return templates
