#!/usr/bin/env python3
"""Retrospective ablations for the frozen Gemma candidate.

This script never changes the frozen method. It reassembles alternatives from
the exact archived validation responses and evaluates them with the official
evaluator so the paper can distinguish component evidence from method
selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import (
    evaluate_matching_predictions,
    load_official_evaluator,
    prediction_row,
    read_jsonl,
)
from run_fresh_gemma_pipeline import (
    AREA_STAGES,
    dedupe,
    expand,
    expand_capacity,
    index,
    parse_responses,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESPONSES = (
    ROOT
    / "reproduction"
    / "gemma31b_robust_v1"
    / "archived"
    / "validation"
    / "packs"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def parse_components(pack_dir: Path) -> dict[str, dict[tuple[str, str], list[str]]]:
    names = {
        "definition": "definition",
        "award_concise": "award_concise",
        "award_canonical": "award_canonical",
        "award_decompose": "award_decompose",
        "stock_direct": "stock_direct",
        "border_direct": "border_direct",
        "area_numeric": "area_numeric",
        "capacity_numeric": "capacity_numeric",
        "capacity_context": "capacity_context_fewshot3",
    }
    components = {
        name: index(parse_responses(pack_dir / f"{pack}.responses.jsonl"))
        for name, pack in names.items()
    }
    for threshold in range(1, 6):
        components[f"death_t{threshold}"] = index(
            parse_responses(pack_dir / "death_consensus.responses.jsonl", min_count=threshold)
        )
    return components


def assemble_variant(
    inputs: list[dict],
    components: dict[str, dict[tuple[str, str], list[str]]],
    policies: dict[str, str],
) -> list[dict]:
    rows: list[dict] = []
    for source in inputs:
        key = (source["SubjectEntity"], source["Relation"])
        relation = source["Relation"]
        policy = policies.get(relation, "definition")
        if policy == "definition":
            values = components["definition"].get(key, [])
        elif policy.startswith("award_"):
            packs = policy.removeprefix("award_").split("+")
            values = dedupe(
                [
                    value
                    for pack in packs
                    for value in components[f"award_{pack}"].get(key, [])
                ]
            )[:90]
        elif policy == "stock_direct":
            values = components["stock_direct"].get(key, [])
        elif policy == "stock_fallback":
            values = components["stock_direct"].get(key, []) or components["definition"].get(key, [])
        elif policy == "border_direct":
            values = components["border_direct"].get(key, [])
        elif policy == "area_raw":
            values = components["area_numeric"].get(key, [])
        elif policy == "area_expanded":
            values = expand(components["area_numeric"].get(key, []), AREA_STAGES)
        elif policy == "capacity_raw":
            values = components["capacity_numeric"].get(key, [])
        elif policy == "capacity_expanded":
            values = expand_capacity(components["capacity_numeric"].get(key, []))
        elif policy == "capacity_context":
            values = components["capacity_context"].get(key, [])
        elif policy == "capacity_final":
            values = expand_capacity(components["capacity_numeric"].get(key, []))
            if not values:
                values = components["capacity_context"].get(key, [])
        elif policy.startswith("death_t"):
            values = components[policy].get(key, [])
        else:
            raise ValueError(f"Unknown policy: {policy}")
        rows.append(prediction_row(source, values))
    return rows


def metric_record(name: str, rows: list[dict], gold: list[dict], note: str) -> dict:
    metrics = evaluate_matching_predictions(rows, gold)
    all_rows = metrics["*** All Relations ***"]
    return {
        "name": name,
        "note": note,
        "macro_p": all_rows["macro-p"],
        "macro_r": all_rows["macro-r"],
        "macro_f1": all_rows["macro-f1"],
        "avg_predictions": all_rows["avg. #preds"],
        "empty_predictions": int(all_rows["#empty preds"]),
        "metrics": metrics,
    }


def row_error_analysis(rows: list[dict], gold: list[dict]) -> dict[str, dict[str, int]]:
    evaluator = load_official_evaluator()
    row_scores = evaluator.evaluate_per_sr_pair(rows, gold, evaluator.RELATION_TYPE)
    counts: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    for score in row_scores:
        relation = score["Relation"]
        predicted = score["total_pred"]
        expected = score["total_gt"]
        true_positive = score["tp"]
        if predicted == 0 and expected == 0:
            category = "correct_empty"
        elif predicted == 0 and expected > 0:
            category = "false_empty"
        elif predicted > 0 and expected == 0:
            category = "false_nonempty"
        elif true_positive == predicted == expected:
            category = "exact_set"
        elif true_positive == predicted < expected:
            category = "incomplete_subset"
        elif true_positive == expected < predicted:
            category = "overcomplete_superset"
        elif true_positive > 0:
            category = "mixed_overlap"
        else:
            category = "wrong_nonempty"
        counts[relation][category] += 1
        counts[relation]["rows"] += 1
    return {relation: dict(values) for relation, values in sorted(counts.items())}


def paired_effect_analysis(
    baseline_rows: list[dict],
    final_rows: list[dict],
    gold: list[dict],
    *,
    seed: int,
    bootstrap_samples: int,
) -> dict:
    """Compare official per-row F1 and bootstrap the paired mean difference."""
    evaluator = load_official_evaluator()
    baseline_scores = evaluator.evaluate_per_sr_pair(
        baseline_rows, gold, evaluator.RELATION_TYPE
    )
    final_scores = evaluator.evaluate_per_sr_pair(final_rows, gold, evaluator.RELATION_TYPE)
    if len(baseline_scores) != len(final_scores):
        raise ValueError("Paired score vectors have different lengths")

    relation_counts: dict[str, defaultdict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    relation_deltas: dict[str, list[float]] = defaultdict(list)
    deltas: list[float] = []
    for baseline, final in zip(baseline_scores, final_scores, strict=True):
        baseline_key = (baseline["SubjectEntity"], baseline["Relation"])
        final_key = (final["SubjectEntity"], final["Relation"])
        if baseline_key != final_key:
            raise ValueError(f"Paired row mismatch: {baseline_key} != {final_key}")
        delta = final["f1"] - baseline["f1"]
        deltas.append(delta)
        relation_deltas[baseline["Relation"]].append(delta)
        outcome = "improved" if delta > 0 else "degraded" if delta < 0 else "tied"
        relation_counts[baseline["Relation"]][outcome] += 1
        relation_counts[baseline["Relation"]]["rows"] += 1

    def bootstrap_interval(values: list[float], bootstrap_seed: int) -> dict:
        rng = random.Random(bootstrap_seed)
        sample_size = len(values)
        means = sorted(
            sum(values[rng.randrange(sample_size)] for _ in range(sample_size))
            / sample_size
            for _ in range(bootstrap_samples)
        )

        def percentile(probability: float) -> float:
            position = probability * (bootstrap_samples - 1)
            lower = int(position)
            upper = min(lower + 1, bootstrap_samples - 1)
            fraction = position - lower
            return means[lower] * (1 - fraction) + means[upper] * fraction

        return {
            "seed": bootstrap_seed,
            "samples": bootstrap_samples,
            "confidence_level": 0.95,
            "lower": percentile(0.025),
            "upper": percentile(0.975),
        }

    sample_size = len(deltas)

    overall = defaultdict(int)
    for counts in relation_counts.values():
        for key, value in counts.items():
            overall[key] += value
    return {
        "baseline": "direct_definition_all",
        "comparison": "final_frozen",
        "mean_row_f1_difference": sum(deltas) / sample_size,
        "improved": overall["improved"],
        "degraded": overall["degraded"],
        "tied": overall["tied"],
        "rows": overall["rows"],
        "paired_bootstrap": bootstrap_interval(deltas, seed),
        "by_relation": {
            relation: {
                **dict(counts),
                "mean_row_f1_difference": sum(relation_deltas[relation])
                / len(relation_deltas[relation]),
                "paired_bootstrap": bootstrap_interval(
                    relation_deltas[relation], seed + offset + 1
                ),
            }
            for offset, (relation, counts) in enumerate(
                sorted(relation_counts.items())
            )
        },
    }


def response_archive_census(pack_dir: Path) -> dict:
    files = sorted(pack_dir.glob("*.responses.jsonl"))
    rows = [row for path in files for row in read_jsonl(path)]
    return {
        "files": len(files),
        "responses": len(rows),
        "elapsed_seconds_sum": sum(float(row.get("elapsed_sec", 0)) for row in rows),
        "attempts_sum": sum(int(row.get("attempts", 1)) for row in rows),
        "responses_requiring_retry": sum(int(row.get("attempts", 1)) > 1 for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses-dir", type=Path, default=DEFAULT_RESPONSES)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260806)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    inputs = read_jsonl(args.input)
    components = parse_components(args.responses_dir)
    direct = {row["Relation"]: "definition" for row in inputs}
    final = {
        "awardWonBy": "award_decompose+concise+canonical",
        "companyTradesAtStockExchange": "stock_fallback",
        "countryLandBordersCountry": "border_direct",
        "hasArea": "area_expanded",
        "hasCapacity": "capacity_final",
        "personHasCityOfDeath": "death_t4",
    }

    variants: list[tuple[str, dict[str, str], str]] = [
        ("direct_definition_all", direct, "One zero-shot definition prompt per row."),
        ("final_frozen", final, "Exact frozen candidate."),
    ]
    for relation, policy in final.items():
        incremental = dict(direct)
        incremental[relation] = policy
        variants.append((f"direct_plus_{relation}", incremental, f"Direct baseline with only {relation} replaced by its final policy."))
        leave_one_out = dict(final)
        leave_one_out[relation] = "definition"
        variants.append((f"final_without_{relation}", leave_one_out, f"Final system with {relation} reverted to the definition pack."))

    relation_variants = {
        "awardWonBy": [
            "award_decompose", "award_concise", "award_canonical",
            "award_decompose+concise", "award_decompose+canonical",
            "award_concise+canonical", "award_decompose+concise+canonical",
        ],
        "companyTradesAtStockExchange": ["definition", "stock_direct", "stock_fallback"],
        "countryLandBordersCountry": ["definition", "border_direct"],
        "hasArea": ["definition", "area_raw", "area_expanded"],
        "hasCapacity": ["definition", "capacity_raw", "capacity_expanded", "capacity_context", "capacity_final"],
        "personHasCityOfDeath": ["definition", "death_t1", "death_t2", "death_t3", "death_t4", "death_t5"],
    }
    for relation, policies in relation_variants.items():
        for policy in policies:
            config = dict(final)
            config[relation] = policy
            variants.append((f"relation_{relation}__{policy}", config, f"Retrospective {relation} policy comparison; other relations remain final."))

    records = []
    predictions: dict[str, list[dict]] = {}
    for name, policies, note in variants:
        rows = assemble_variant(inputs, components, policies)
        predictions[name] = rows
        records.append(metric_record(name, rows, inputs, note))

    report = {
        "purpose": "retrospective artifact-backed analysis; not post-hoc modification of the frozen method",
        "input": display_path(args.input),
        "input_sha256": sha256(args.input),
        "responses_dir": display_path(args.responses_dir),
        "response_hashes": {
            path.name: sha256(path)
            for path in sorted(args.responses_dir.glob("*.responses.jsonl"))
        },
        "response_archive_census": response_archive_census(args.responses_dir),
        "variants": records,
        "paired_direct_to_final": paired_effect_analysis(
            predictions["direct_definition_all"],
            predictions["final_frozen"],
            inputs,
            seed=args.bootstrap_seed,
            bootstrap_samples=args.bootstrap_samples,
        ),
        "final_error_categories": row_error_analysis(predictions["final_frozen"], inputs),
    }
    report_path = args.output_dir / "ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (args.output_dir / "ablation_summary.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            delimiter="\t",
            fieldnames=["name", "macro_p", "macro_r", "macro_f1", "avg_predictions", "empty_predictions", "note"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow({key: record[key] for key in writer.fieldnames})

    print(json.dumps({"report": str(report_path), "variants": len(records), "report_sha256": sha256(report_path)}, indent=2))


if __name__ == "__main__":
    main()
