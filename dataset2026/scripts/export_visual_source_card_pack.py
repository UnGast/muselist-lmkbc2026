#!/usr/bin/env python3
"""Export target-label-blind visual source-card prompts for Muse Glimmer.

The generated PNGs contain only the official subject string, relation name, and
the corresponding public property label.  They add no factual information; the
purpose is to test whether the model's visual pathway exposes a different
closed-book memory signal from the existing text-only prompts.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
SUPPORTED = {
    "hasCapacity": ("capacity", "P1083", "maximum spectator/event capacity", "one integer string"),
    "personHasCityOfDeath": ("place of death", "P20", "city or municipality of death", "one English city label"),
}
VARIANTS = ("infobox", "knowledge_graph")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNS.ttf" if not bold else "/System/Library/Fonts/SFNS-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrapped(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, width: int, font_obj: ImageFont.ImageFont, fill: str) -> int:
    lines = textwrap.wrap(value, width=width, break_long_words=False, break_on_hyphens=False) or [""]
    y = xy[1]
    for line in lines:
        draw.text((xy[0], y), line, font=font_obj, fill=fill)
        box = draw.textbbox((xy[0], y), line or " ", font=font_obj)
        y += box[3] - box[1] + 10
    return y


def card_png(subject: str, relation: str, variant: str) -> bytes:
    field, prop, description, _ = SUPPORTED[relation]
    image = Image.new("RGB", (1280, 720), "#f7f8fa")
    draw = ImageDraw.Draw(image)
    title_font = font(46, bold=True)
    body_font = font(34)
    label_font = font(27, bold=True)
    small_font = font(25)

    if variant == "infobox":
        draw.rounded_rectangle((100, 55, 1180, 665), radius=20, fill="#ffffff", outline="#a2a9b1", width=4)
        draw.rectangle((100, 55, 1180, 145), fill="#eaecf0")
        y = wrapped(draw, (145, 74), subject, 42, title_font, "#202122")
        y = max(y + 38, 210)
        draw.text((155, y), "Encyclopedia infobox", font=label_font, fill="#54595d")
        y += 68
        draw.text((155, y), "Entity", font=label_font, fill="#202122")
        wrapped(draw, (430, y), subject, 46, body_font, "#202122")
        y += 105
        draw.text((155, y), field.title(), font=label_font, fill="#202122")
        draw.rounded_rectangle((430, y - 10, 1090, y + 58), radius=8, fill="#fff4ce", outline="#d6b656", width=3)
        draw.text((465, y + 2), "[ recall exact value ]", font=body_font, fill="#6b5500")
        y += 105
        draw.text((155, y), "Field meaning", font=label_font, fill="#202122")
        wrapped(draw, (430, y), description, 45, small_font, "#54595d")
    else:
        draw.rounded_rectangle((85, 65, 1195, 655), radius=24, fill="#111827", outline="#334155", width=4)
        draw.text((135, 105), "STRUCTURED MEMORY CARD", font=label_font, fill="#93c5fd")
        y = wrapped(draw, (135, 180), subject, 38, title_font, "#f8fafc")
        y += 42
        draw.text((135, y), f"wd:ENTITY   wdt:{prop}   ?value", font=body_font, fill="#a7f3d0")
        y += 92
        draw.text((135, y), f"Property: {field} — {description}", font=small_font, fill="#cbd5e1")
        y += 82
        draw.rounded_rectangle((135, y, 1115, y + 92), radius=12, fill="#1e293b", outline="#64748b", width=3)
        draw.text((175, y + 25), "?value = [ recall from internal memory ]", font=body_font, fill="#fde68a")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False, compress_level=9)
    return buffer.getvalue()


def messages(subject: str, relation: str, variant: str) -> tuple[list[dict[str, object]], str]:
    _, prop, description, answer_format = SUPPORTED[relation]
    png = card_png(subject, relation, variant)
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    system = (
        "Answer a closed-book knowledge-base query from internal model memory only. "
        "The image is a deterministic visual rendering of the supplied task text and contains no external facts. "
        "Do not browse, retrieve, call tools, or infer a generic plausible value. "
        "Return JSON only with exact schema {\"ObjectEntities\":[\"answer\"]}; use an empty list when the exact fact is not remembered."
    )
    user_text = (
        f"Read the exact entity name from the visual card. Relation: {relation}. "
        f"The requested property is {prop}, meaning {description}. Required answer: {answer_format}. "
        "Recall the entity-specific value and return only the JSON."
    )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": user_text},
            ],
        },
    ], hashlib.sha256(png).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasCapacity,personHasCityOfDeath")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    relations = [value.strip() for value in args.relations.split(",") if value.strip()]
    variants = [value.strip() for value in args.variants.split(",") if value.strip()]
    if set(relations) - SUPPORTED.keys():
        raise SystemExit(f"Unsupported relations: {sorted(set(relations) - SUPPORTED.keys())}")
    if set(variants) - set(VARIANTS):
        raise SystemExit(f"Unsupported variants: {sorted(set(variants) - set(VARIANTS))}")

    source = read_jsonl(args.input)
    requests = []
    for relation in relations:
        rows = [row for row in source if row["Relation"] == relation][args.offset :]
        if args.limit:
            rows = rows[: args.limit]
        for position, row in enumerate(rows, start=args.offset + 1):
            for sample_index, variant in enumerate(variants):
                prompt, image_sha = messages(str(row["SubjectEntity"]), relation, variant)
                requests.append({
                    "request_id": f"visual-{relation}-{position:03d}-{variant}",
                    "row_index": position,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "mode": "visual_source_card",
                    "visual_variant": variant,
                    "image_sha256": image_sha,
                    "model": args.model,
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                    "prompt_sha256": hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                    "messages": prompt,
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Target-label-blind same-model visual-pathway memory gate; cards contain task text only.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "relations": relations,
        "variants": variants,
        "offset": args.offset,
        "limit": args.limit,
        "request_count": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
