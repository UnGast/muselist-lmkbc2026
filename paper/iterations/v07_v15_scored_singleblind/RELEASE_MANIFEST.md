# MuseList scored-paper professor-revision manifest

This is a new additive paper iteration for
`lmkbc2026-muse-glimmer30b-v15-award-substantial-list`. It follows
`CANDIDATE_TO_PAPER_WORKFLOW.md` and `paper/PAPER_AND_SUPPLEMENT_SPEC.md` and
does not replace any earlier paper or experiment record.

## Frozen scored artifact

- Official Codabench hidden-test macro-F1: `0.6663`
- Submitted ZIP:
  `dataset2026/runs/candidate_muse_v15_award_substantial_list_test/submission.zip`
- ZIP SHA-256:
  `ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`
- Contained test predictions SHA-256:
  `c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182`
- Validation macro-F1: `0.6675598617305407`
- Validation predictions SHA-256:
  `24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5`

The Codabench submission ID, timestamp, and leaderboard rank are not available
in the local record and are intentionally not inferred.

## Final documents

- `main.pdf` — 7 pages: six ACL main-content pages plus references,
  SHA-256 `ff572030491fe76bf1a89df248bfa683cf8cc3580a2acbfbfe93aed110d0375c`
- `supplement.pdf` — 14 A4 pages,
  SHA-256 `75007074b8c740d2648dac6265fba44bffa87caf14394cfcad2ed1e895a4f6dd`
- `main_anonymous.pdf` — anonymous 7-page build,
  SHA-256 `62a8ac559d7590716f0bc0119227eba3bf8368b494a5be474175c65ed889941b`
- `supplement_anonymous.pdf` — anonymous 14-page build,
  SHA-256 `e2075b148fb633c6f4f268df45b064900f49691c5e686e2874dc9789b7bf790a`
- `main.tex` — SHA-256
  `c0f680bc8c59de44c35a9299c5726d6e7970cb519fcd1f50be4a001257a2f441`
- `supplement.tex` — SHA-256
  `5cfb4367c5568262bb9c8ca5c81cfb42f539d2703f956d155059bfbdd3f3095a`

Adrian Zimmermann is the confirmed author and is affiliated with Technische
Universität Dresden and ScaDS.AI Dresden/Leipzig. Simon Razniewski remains a
prospective co-author and is not listed without explicit authorship and
affiliation confirmation.

## Exact archived-response reconstruction

Run from the repository root:

```bash
bash reproduce_scored_submission.sh
```

The command creates a private Python 3.12 environment from the fully pinned
`requirements-replay.txt` file if needed, reconstructs the initial pipeline
from archived raw model responses, replays every semantic transformation,
evaluates validation, creates the deterministic test ZIP, and fails unless the
release manifest matches. The replay and fresh-driver contract regression both
pass after this revision.

Replay-control identities:

- `requirements-replay.txt`: `5e8078856f1177aec709fd539801ab2146da4547b8adb49c08d2853c8a69c7bf`
- `prepare_replay_env.sh`: `f53be666f1c7a124e7fdcdfa948fe3be96d4083bed3f30eb7cc212e89449b98c`
- `reproduce_full_v15.sh`: `577cd0829076154137322514bb6370f0c2e78cca694246af3f04c9fa7528fb7a`
- `execution_accounting.json`: `0e4d57d26cdfd9e21f2c45575291c1237666bb74d9c7414bf7ba7367150abcf2`

The exact-reproduction contract begins from archived model responses. A fresh
call to the mutable hosted endpoint is a separate procedural contract and is
not claimed to reproduce identical bytes.

## Fresh-call procedural replication

The run_fresh_v15.sh entry point executes the complete method with newly made
model calls. Its pinned fresh_v15_config.json is frozen before either split.
Inference receives subject/relation-only projections; this is projection-based
label exclusion rather than operating-system process isolation. Residual and conditional
list prompt packs are regenerated from same-run parents. Per-stage reports bind
parent, pack, response, exporter/parser, and output hashes and retain provider
metadata, attempts, usage, and cost fields when returned. The test_fresh_v15.sh
contract suite reproduces the exact archived validation/test predictions and
scored ZIP through this dynamic driver without making external calls.

Fresh-workflow identities:

- `fresh_v15_config.json`: `a8626142c3c6d00097f4af98890fcda640b6d36c498e0aa998fc362d8ff2eb0c`
- `run_fresh_muse_v15.py`: `4f73af3b9459cde5c854c6fc52d8594f8a183ed5779b53da7a47d590d20800f9`
- `run_fresh_v15.sh`: `ffc81a3b493724bfa1db05c57c3fb233bb1a7cc255bccca8d78ac2120251b68e`
- `test_fresh_v15_contract.py`: `c4f71d72ea25252aaa98ade9eb483a600f2d9bc15eac93bab841741743fed7f4`
- `test_fresh_v15.sh`: `a11e1bc57ade5c28fce227c4c7066de4cde564bc262faf3107ee0b4e4c439bbe`

## QA and review record

- Compiled with Tectonic and the vendored ACL single-blind style.
- All 7 paper and 14 supplement pages were rendered and inspected individually
  after the substantive revisions. Local QA rasters are under
  `render/v103-professor-final2/`; they are not part of the sanitized public tree.
- No overfull horizontal content, unresolved references, unresolved citations,
  clipping, overlap, or missing glyphs remain.
- Independent subagent review covered layout, visual hierarchy, scientific
  content, challenge compliance, and reproducibility. Its findings led to a
  second branch-level figure, explicit stock/award intermediates, a supportable
  model-choice claim, and clear separation of local replay from recorded
  Codabench metadata.
- Intermediate snapshots are preserved under `versions/v00_from_v06/`,
  `versions/v01_scored_content/`, `versions/v02_critic_revised/`, and
  `versions/v03_semantic_lineage/`, with the dual-contract release preserved at
  `versions/v04_dual_reproduction_contracts/`, the corrected institutional
  affiliation at `versions/v05_tud_scadsai_affiliation/`, and this professor
  revision at `versions/v06_professor_revision/`.

## Public release

The sanitized release tree is `release/muselist-lmkbc2026/` and the immutable
public release is
<https://github.com/UnGast/muselist-lmkbc2026/tree/v1.0.3>.
