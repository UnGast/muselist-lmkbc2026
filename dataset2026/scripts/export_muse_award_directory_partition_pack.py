#!/usr/bin/env python3
"""Continue official award-directory exports in disjoint surname partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl
from export_muse_award_directory_path_route import path_from

MODEL = "meta/muse-glimmer-30b"
PARTITIONS = ("A-E", "F-J", "K-O", "P-T", "U-Z")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path_responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = []
    for row in read_jsonl(args.path_responses):
        url = path_from(raw_content(row))
        if not url:
            continue
        subject = str(row["SubjectEntity"])
        for part_index, part in enumerate(PARTITIONS):
            prefix = (f"OFFICIAL AWARD DIRECTORY EXPORT\nURL: {url}\nExact award: {subject}\n"
                      f"Surname index: {part}\nrecipient\tyear\n")
            system = (
                "Continue the unfinished official award-directory export from internal pretrained memory. Treat the "
                "supplied exact URL as the source key. Emit only direct recipients whose family name or institutional "
                f"entry sorts in the requested index {part}, with optional award year, one tab-separated row each. "
                "Continue as many specifically remembered directory rows as possible. Exclude nominees, judges, presenters, "
                "related awards, plausible guesses, prose, headings, URLs, browsing, and tools."
            )
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": f"Continue only the {part} direct-recipient directory slice."},
                        {"role": "assistant", "content": prefix}]
            output.append({"request_id": f"award-directory-part-{row['row_index']:03d}-{part_index:02d}",
                           "row_index": row["row_index"], "sample_index": part_index,
                           "SubjectEntity": subject, "Relation": "awardWonBy", "variant": part,
                           "directory_url": url, "assistant_prefill": prefix, "model": MODEL,
                           "temperature": 0.0, "max_tokens": 8192, "messages": messages,
                           "prompt_sha256": hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()})
    args.output.parent.mkdir(parents=True, exist_ok=True); write_jsonl(args.output, output)
    report={"requests":len(output),"subjects":len({row['SubjectEntity'] for row in output}),"partitions":list(PARTITIONS)}
    args.output.with_suffix('.manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
