#!/usr/bin/env python3
"""Fast contract tests for the fresh-call v15 driver."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "dataset2026"
SCRIPTS = DATA / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

from lmkbc_utils import read_jsonl, write_jsonl  # noqa: E402
from reconstruct_v15_from_archives import apply_minimal_consensus, apply_v15  # noqa: E402
from run_fresh_muse_v15 import STAGE_SETTINGS, obtain_response, sha256, subject_projection  # noqa: E402


def run_script(name: str, *args: str) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / name), *args], cwd=DATA, check=True, stdout=subprocess.DEVNULL)


class FreshContractTests(unittest.TestCase):
    def test_gold_canaries_cannot_change_inference_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "left.jsonl"
            right = root / "right.jsonl"
            write_jsonl(left, [{"SubjectEntity": "A", "Relation": "awardWonBy", "ObjectEntities": ["SECRET"]}])
            write_jsonl(right, [{"SubjectEntity": "A", "Relation": "awardWonBy", "ObjectEntities": ["CANARY"]}])
            projected_left = root / "projected-left.jsonl"
            projected_right = root / "projected-right.jsonl"
            subject_projection(left, projected_left)
            subject_projection(right, projected_right)
            self.assertEqual(projected_left.read_bytes(), projected_right.read_bytes())
            self.assertEqual(read_jsonl(projected_left)[0]["ObjectEntities"], [])

    def test_residual_pack_tracks_parent_but_independent_pack_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "input.jsonl"
            write_jsonl(inputs, [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "ObjectEntities": []}])
            parent_a = root / "parent-a.jsonl"
            parent_b = root / "parent-b.jsonl"
            write_jsonl(parent_a, [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "ObjectEntities": ["Alice"]}])
            write_jsonl(parent_b, [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "ObjectEntities": ["Bob"]}])
            residual_a = root / "residual-a.jsonl"
            residual_b = root / "residual-b.jsonl"
            run_script("export_muse_assistant_prefill_award_residual_pack.py", "--input", str(inputs), "--base", str(parent_a), "--output", str(residual_a), "--limit", "0")
            run_script("export_muse_assistant_prefill_award_residual_pack.py", "--input", str(inputs), "--base", str(parent_b), "--output", str(residual_b), "--limit", "0")
            self.assertNotEqual(sha256(residual_a), sha256(residual_b))
            syntax_a = root / "syntax-a.jsonl"
            syntax_b = root / "syntax-b.jsonl"
            run_script("export_muse_assistant_prefill_award_pack.py", "--input", str(inputs), "--output", str(syntax_a), "--limit", "0")
            run_script("export_muse_assistant_prefill_award_pack.py", "--input", str(inputs), "--output", str(syntax_b), "--limit", "0")
            self.assertEqual(syntax_a.read_bytes(), syntax_b.read_bytes())

    def test_list_table_request_set_tracks_fresh_slug(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remembered = root / "remembered.jsonl"
            absent = root / "absent.jsonl"
            common = {"request_id": "award-wikilist-slug-001", "row_index": 1, "SubjectEntity": "Prize A", "Relation": "awardWonBy"}
            write_jsonl(remembered, [{**common, "raw": json.dumps({"list_article_slug": "List_of_Prize_A_laureates", "table_section": None})}])
            write_jsonl(absent, [{**common, "raw": json.dumps({"list_article_slug": None, "table_section": None})}])
            ledger_yes = root / "ledger-yes.jsonl"
            ledger_no = root / "ledger-no.jsonl"
            run_script("export_muse_award_wikipedia_list_route.py", "--slug-responses", str(remembered), "--output", str(ledger_yes), "--limit", "0", "--scored-original")
            run_script("export_muse_award_wikipedia_list_route.py", "--slug-responses", str(absent), "--output", str(ledger_no), "--limit", "0", "--scored-original")
            self.assertEqual(len(read_jsonl(ledger_yes)), 1)
            self.assertEqual(len(read_jsonl(ledger_no)), 0)

    def test_policy_values_are_executable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "ObjectEntities": ["Parent"]}]
            syntax = root / "syntax.jsonl"
            write_jsonl(syntax, [
                {"SubjectEntity": "Prize A", "Relation": "awardWonBy", "syntax": "wikitext_ledger", "variant": "wikitext_ledger", "raw": "Alice\n* Bob"},
                {"SubjectEntity": "Prize A", "Relation": "awardWonBy", "syntax": "tsv_ledger", "variant": "tsv_ledger", "raw": "2000\tAlice\n2001\tBob"},
                {"SubjectEntity": "Prize A", "Relation": "awardWonBy", "syntax": "json_ledger", "variant": "json_ledger", "raw": '{"recipients":["Alice"]}'},
            ])
            support_two = apply_minimal_consensus(base, syntax, min_support=2)
            support_three = apply_minimal_consensus(base, syntax, min_support=3)
            self.assertIn("Bob", support_two[0]["ObjectEntities"])
            self.assertNotIn("Bob", support_three[0]["ObjectEntities"])

            slugs = root / "slugs.jsonl"
            ledger = root / "ledger.jsonl"
            write_jsonl(slugs, [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "raw": '{"list_article_slug":"List_of_Prize_A"}'}])
            write_jsonl(ledger, [{"SubjectEntity": "Prize A", "Relation": "awardWonBy", "raw": "2000 || Alice\n2001 || Bob"}])
            accepted = apply_v15(base, slugs, ledger, slug_prefix="List_of_", min_unique_recipients=2)
            rejected = apply_v15(base, slugs, ledger, slug_prefix="List_of_", min_unique_recipients=3)
            self.assertEqual(accepted[0]["ObjectEntities"], ["Alice", "Bob"])
            self.assertEqual(rejected[0]["ObjectEntities"], ["Parent"])

    def test_merged_resume_rejects_changed_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = root / "pack.jsonl"
            output = root / "stage.responses.jsonl"
            row = {"request_id": "one", "SubjectEntity": "A", "Relation": "awardWonBy", "prompt_sha256": "p"}
            write_jsonl(pack, [row])
            write_jsonl(output, [{**row, "raw": "[]"}])
            output.with_name(f"{output.stem}.pack.sha256").write_text("wrong\n")
            with self.assertRaisesRegex(RuntimeError, "changed pack"):
                obtain_response(
                    mode="fresh", split="validation", stage="syntax", pack=pack,
                    output=output, settings=STAGE_SETTINGS["syntax"], resume=True,
                )


if __name__ == "__main__":
    unittest.main()
