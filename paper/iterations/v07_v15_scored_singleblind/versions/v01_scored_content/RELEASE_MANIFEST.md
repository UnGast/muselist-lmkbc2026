# MuseList v15 paper release manifest

This additive paper iteration follows `CANDIDATE_TO_PAPER_WORKFLOW.md`,
`paper/PAPER_AND_SUPPLEMENT_SPEC.md`, and the prior-paper structure review. It
does not replace any earlier paper iteration.

## Final documents

- `muselist_v15_lmkbc2026_paper.pdf` — 5 A4 pages, ACL review layout,
  SHA-256 `d0c1a3ebe8cd791c131c4fd1e0f9f10a2b793e0e8bca92d3c5e0a3573fcddf5b`
- `muselist_v15_lmkbc2026_supplement.pdf` — 11 A4 pages,
  SHA-256 `a47c79d229a9fcfede245293b4915cc1c8e4d5743c875059cf709523462a4fff`
- `main.tex` — SHA-256
  `1c50e14297f508de0631af4aa9860070296a03a8e110fad00ef46600b0c7ae4a`
- `supplement.tex` — SHA-256
  `5beeb0000b7da69ae5fa8a7e34b5af2e3a5f51fbd775d97e16be4f314b433d74`

## Exact system reconstruction

Run from the repository root:

```bash
bash paper/iterations/v06_v15_real_acl/reproduce_full_v15.sh
```

The command reconstructs v8 from archived model responses, replays every
v9/v11/v12/v13/v15 deterministic transform, evaluates validation, creates the
test ZIP, and fails unless all intermediate and final hashes match. Verified
outputs:

- validation macro-F1: `0.6675598617305407`
- validation predictions SHA-256:
  `24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5`
- test predictions SHA-256:
  `c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182`
- deterministic test ZIP SHA-256:
  `ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`

## QA record

- Compiled with Tectonic using the vendored ACL style and portable
  Times-compatible `newtx` fonts.
- All 5 main-paper and 11 supplement pages were rendered at 144 dpi and
  inspected individually and as contact sheets under `render/`.
- No overfull boxes, unresolved references, unresolved citations, clipping,
  overlap, missing glyphs, or unembedded fonts remain.
- An independent subagent reviewed all pages. Its blocking findings—font
  compliance, released-train label-use wording, and adaptive validation
  framing—were corrected before the final render.
- Immutable source/PDF snapshots are retained under `versions/v00`,
  `versions/v01_full_lineage`, and `versions/v02_critic_revised`.
