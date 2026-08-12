#!/usr/bin/env python3
"""Score full capacity recall with independently elicited digit checksums."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def values(row):
    out = []
    for value in row.get("ObjectEntities", []):
        out.extend(value if isinstance(value, list) else [value])
    return tuple(str(x) for x in out)


def load_predictions(path):
    return {r["SubjectEntity"]: values(r) for r in map(json.loads, path.open()) if r["Relation"] == "hasCapacity"}


def f1(pred, gold, keys):
    total = 0
    for key in keys:
        p, g = set(pred.get(key, ())), set(gold[key])
        if p and g:
            pr, rc = len(p & g) / len(p), len(p & g) / len(g)
            total += 2 * pr * rc / (pr + rc) if pr + rc else 0
    return total / len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    gold = load_predictions(args.gold)
    base = load_predictions(args.base)
    rows = list(map(json.loads, args.responses.open()))
    response_keys = list(dict.fromkeys(row["SubjectEntity"] for row in rows))
    keys = [key for key in response_keys if key in gold]
    base = {key: base.get(key, ()) for key in keys}
    probes = {key: {} for key in keys}
    for row in rows:
        key, variant, raw = row["SubjectEntity"], row["variant"], row.get("raw", "")
        if variant == "full_digits":
            match = re.search(r"(?<!\d)(\d[\d, ]*)(?!\d)", raw)
            probes[key][variant] = re.sub(r"\D", "", match.group(1)) if match else ""
        else:
            try:
                probes[key][variant] = json.loads(raw)
            except Exception:
                probes[key][variant] = {}
    full, signature_ok, checksum_ok = {}, {}, {}
    for key in keys:
        value = probes[key].get("full_digits", "")
        full[key] = (value,) if value else ()
        sig = probes[key].get("digit_signature", {})
        chk = probes[key].get("arithmetic_checksum", {})
        sig_ok = bool(value and sig.get("digits") == len(value) and sig.get("first2") == value[:2]
                      and sig.get("last3") == value[-3:])
        chk_ok = bool(value and chk.get("digit_sum") == sum(map(int, value))
                      and chk.get("mod97") == int(value) % 97)
        signature_ok[key] = full[key] if sig_ok else ()
        checksum_ok[key] = full[key] if chk_ok else ()
    policies = {
        "base": base,
        "full_digits": full,
        "full_signature_ok": signature_ok,
        "full_checksum_ok": checksum_ok,
        "full_either_check_ok": {k: full[k] if signature_ok[k] or checksum_ok[k] else () for k in keys},
        "full_both_checks_ok": {k: full[k] if signature_ok[k] and checksum_ok[k] else () for k in keys},
    }
    for name in list(policies)[1:]:
        alternate = policies[name]
        policies[name + "__base_intersection"] = {
            k: tuple(v for v in base[k] if v in set(alternate[k])) for k in keys
        }
        policies[name + "__base_empty_fallback"] = {k: base[k] or alternate[k] for k in keys}
    report = {"subjects": len(keys), "nonempty_raw": sum(bool(r.get("raw")) for r in rows),
              "scores": {name: f1(pred, gold, keys) for name, pred in policies.items()},
              "nonempty": {name: sum(bool(pred[k]) for k in keys) for name, pred in policies.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
