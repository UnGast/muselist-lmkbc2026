# LM-KBC 2026 OpenReview submission checklist

Target date: **2026-08-15**. Submit early enough to inspect the uploaded PDF in OpenReview and replace it if the platform rendering is wrong.

## Official pages

- Shared-task instructions: <https://www.akbc.ws/2026/shared-task.html>
- AKBC 2026 workshop page: <https://www.akbc.ws/2026/>
- LM-KBC OpenReview venue: <https://openreview.net/group?id=EMNLP/2026/Workshop/LM-KBC_Shared_Task>
- OpenReview submission listing: <https://openreview.net/submissions?venue=EMNLP%2F2026%2FWorkshop%2FLM-KBC_Shared_Task>

## Resolve before upload

- The shared-task page says ACL style and at most **six pages of main content**; the general workshop page says **four pages plus references** for shared-task papers. Ask the organizers which limit controls, or keep a four-page fallback ready.
- Confirm whether the OpenReview form is single-blind or double-blind. The project now builds both named and anonymous PDFs; upload the variant required by the live form.
- Confirm whether the appendix is uploaded as a supplementary PDF or only published in the repository. The workshop page warns that appendices may not appear in the proceedings.

## Upload package

- Main paper PDF: inspect author/anonymity state, page count, fonts, links, and every page after OpenReview conversion.
- Supplement PDF if the form permits it.
- Public code and artifact URL if anonymity rules permit it; otherwise enter the anonymized artifact URL required by the form.
- Ensure the abstract and score agree with the scored ZIP: hidden-test macro-F1 **0.6663**.
- Do not upload any PDF containing internal run labels such as `v8`, `v14`, or `v15`.
- Do not include credentials, API keys, private account data, or private test labels.

## Final platform check

1. Download the PDF back from OpenReview.
2. Render every page and compare it with the local final render.
3. Check title, author state, figures, tables, references, and page limit.
4. Record the OpenReview submission ID and timestamp in `SUBMISSION_RECORD.md`.
5. Preserve the exact uploaded PDFs as a new immutable version; do not overwrite this professor-revision iteration.
