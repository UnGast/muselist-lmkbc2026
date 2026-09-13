# Camera-ready exact-detail corrections — 13 September 2026

Submitted to OpenReview on 13 September 2026 (submission 12). This is a new
revision of the locally preserved v17; the accepted v14 remains in the public
repository. See OPENREVIEW_SUBMISSION_RECEIPT.md for submission confirmation.

Two corrections to supplement.tex only:

1. Numerical choice parsing takes the first parsed item if in-pool and ignores
   additional items. Both prose and the execution diagram now reflect this,
   rather than claiming singleton-only input validation. The prompt still asks
   for one choice. This does not change any archived prediction.
2. The test award traversal instruction is quoted exactly: “Begin with the oldest
   specifically remembered edition and work forward.” The ORDER line follows
   the raw-wikitable heading, before the table rows.

The main paper, exact prompt blocks, score tables, traces, model and code are
unchanged. Build with Tectonic from main.tex and supplement.tex; the latter
includes verified_traces.tex. package_camera_ready.py combines both PDFs and
namespaces internal links. Source archive includes all necessary TeX files.

The preserved reproduction-check.txt records the prior replay. A separate new
replay on 13 September also passed. This revision changes documentation only.

The writing-style review is recorded in STYLE_REVIEW.md.
