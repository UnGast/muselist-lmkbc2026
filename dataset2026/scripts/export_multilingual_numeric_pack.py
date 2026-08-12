#!/usr/bin/env python3
"""Export multilingual closed-book numeric prompt packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


PROMPTS = {
    "de": {
        "system": (
            "Du vervollständigst Wissensbasis-Fakten ausschließlich aus internem Modellwissen. Keine Websuche, "
            "keine Werkzeuge und kein Raten. Antworte nur mit gültigem JSON im Schema "
            '{"ObjectEntities":["Wert"]}. Wenn du den exakten Wert nicht erinnerst, nutze eine leere Liste.'
        ),
        "hasArea": "Gib die üblicherweise angegebene Gesamtfläche in Quadratkilometern als reine Zahl an.",
        "hasCapacity": "Gib die üblicherweise angegebene Zuschauerkapazität als reine Zahl an.",
    },
    "es": {
        "system": (
            "Completa hechos de una base de conocimiento usando solo el conocimiento interno del modelo. Sin web, "
            "herramientas ni conjeturas. Responde únicamente con JSON válido según el esquema "
            '{"ObjectEntities":["valor"]}. Si no recuerdas el valor exacto, usa una lista vacía.'
        ),
        "hasArea": "Devuelve el área total normalmente indicada en kilómetros cuadrados como un número sin unidades.",
        "hasCapacity": "Devuelve la capacidad de espectadores normalmente indicada como un número sin unidades.",
    },
    "fr": {
        "system": (
            "Complète des faits de base de connaissances uniquement à partir des connaissances internes du modèle. "
            "Sans web, outil ni supposition. Réponds uniquement en JSON valide selon le schéma "
            '{"ObjectEntities":["valeur"]}. Si tu ne te souviens pas de la valeur exacte, utilise une liste vide.'
        ),
        "hasArea": "Donne la superficie totale habituellement indiquée en kilomètres carrés, sans unité.",
        "hasCapacity": "Donne la capacité de spectateurs habituellement indiquée, sous forme de nombre sans unité.",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=("hasArea", "hasCapacity"), required=True)
    parser.add_argument("--languages", default="de,es,fr")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    languages = [item.strip() for item in args.languages.split(",") if item.strip()]
    unknown = [language for language in languages if language not in PROMPTS]
    if unknown:
        raise SystemExit(f"Unsupported languages: {', '.join(unknown)}")
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == args.relation][args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1 + args.offset):
        for sample_index, language in enumerate(languages):
            prompt = PROMPTS[language]
            requests.append({
                "request_id": f"{row_index:05d}-{sample_index:03d}-{args.relation}-{language}-{row['SubjectEntity']}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": args.relation,
                "language": language,
                "mode": "multilingual_numeric_memory",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": prompt["system"]},
                    {
                        "role": "user",
                        "content": (
                            f"SubjectEntity: {row['SubjectEntity']}\nRelation: {args.relation}\n"
                            f"{prompt[args.relation]}"
                        ),
                    },
                ],
            })
    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": args.relation,
        "languages": languages,
        "limit": args.limit,
        "offset": args.offset,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "subject_count": len(rows),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests / {len(rows)} subjects to {args.output}")


if __name__ == "__main__":
    main()
