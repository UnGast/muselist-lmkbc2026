# Muse v22 Area No-Demonstration Log-Probability Gate

- System ID: `muse-v22-area-nodemo-logprob-gate-20260813`
- Exact validation macro-F1: `0.6893322386737126` (v21: `0.6830164492000284`; delta `+0.0063157894736842`).
- Validation `hasArea` F1: `0.8500000000`; four frozen changes: Gogland `14 -> 21.9`, Torcello `0.78 -> 0.44`, Lake Zaysan `1650 -> 1810`, Adelaide Island `5000 -> 3810`.
- Frozen train rule: candidate clustering tolerance `0.05`; Muse/Fireworks strict in-pool choice; apply only when `answer_mean_margin >= 20.77343735098843`. Strict LOO train area F1 `0.81 -> 0.82`; threshold selected in `99 / 100` folds.
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_area_twelvesource_nodemo_validation_20260813/frozen_evaluation/predictions.jsonl`, SHA-256 `a637c8c6a91179af213a9a936a0cf6c0282c3b4c6efce03d50ff3a949b43397c`.
- Test predictions: `dataset2026/runs/api_smoke/openrouter_muse_area_twelvesource_nodemo_test_20260813/frozen_build/predictions.jsonl`, SHA-256 `ce5c3fff875d81b66e556558273a2ce27b84c711a50e43e1c168ccfca88db039`.
- Test ZIP: `dataset2026/runs/api_smoke/openrouter_muse_area_twelvesource_nodemo_test_20260813/frozen_build/v22_submission.zip`, SHA-256 `e41cd8bda5985f983b6d4aa00540467b8e7a682b4cc2c85444f19aa9e327d2d4`; 475 rows, exact key order, zero schema/duplicate errors, ZIP valid.
- Promotion status: preserved new validation high-water, **unpromoted**. No active pointer, protected candidate, v13/v15/v21 artifact, or paper source/PDF was edited.

## Model-call hashes

- Train selector pack/response: `bafa30e2cb421d8282ada261d6bfbe952cefaa25229182698008975c890142de` / `65d990f106ce1f1873694f709969a51d0839b1cfd80488539e189dfb507ed1c5`.
- Validation temporal: `a9fa4df7996a71f4754f2a086c4ca0aaf6a18be0dbf75341e7be780a4a583c96` / `defd4a3501907503da87df450918f4afc9f6458a8f099cbbbad0a62f61f16104`.
- Validation geometry/native/wiki-slug/coordinate combined call response: packs `73ba9c254a46a0360a92131cda3a84e859a7fb91c93a6fe739e726763c15473d`, `73ae52c586190ba4a06094b81ee19a167e52f71a61312f2fa92e5de6950bd3ff`, `c296eacbd75f39d7f56cafaafde7e49c2f3ee577afb03bbd772f68a37963b306`, `67d77dc5d4bbe6f1fa3ea9649cec585bc4fb47497decf45d9db897e20cd1ecfd`; combined response `2c93231ac4c0bb1f709c6907c8637b26ad799c17ca2c2867f8ced2290c5abc74`.
- Validation prefill: `908817fcb401bb2f9a6b679a2c7456ddb509f9102ad8adbb57e0c508d2685e0d` / `54449bda26a59410a2277fff8d2287bc4a9ab501fb5cb660d08aaec8c186ac03`.
- Validation wiki-value: `f8b49f8ab08bd2146b2729ac7fc30fd6f290c98db71aff1e1f9c115ae33b50f4` / `119360f564807fb8d4dab112ce0c2a93f2891eccc72bbfa99245d7af434f9295`.
- Validation coordinate-value: `bc3dd290d977a3d57320d047f635aa0b6e654bd93bfa7de57f610b6c7d9fa46d` / `00cdd58091ce403b3afdeafcc151e881bb1218dbc1f11636fa9420d4ec6e3cdf`.
- Validation selector: `fe05af5fc16648f5d3dd347cd15b4482f8e58392975456a90e993bdafe42b349` / `f9a8f258ffb7fa82ed6b3688a0e8c13a9b1e78a50add6ef36264e42cb99f1384`.
- Test temporal: `230d3eaf37118273dd206c33ca0053b28bc81d63214c2b74d1ca94c264eb2ab6` / `06da1780f499e98f1f0aa2272290e00a00b4a9c26275535b2cee181bf0490e4a`.
- Test geometry: `488e3572c336866b6c4a0b72804b1668a2422f7557468816de472d1c940022a2` / `51dd61868cde55c3ff138904744bbfdb22c808ab7804b12e347032c2e60d2a9a`.
- Test prefill: `9aeba6f4e67b4baaeb532aee67d5795d457d0c12727215f0a042ad8d9c904ef0` / `27ca47e7d41fc5e39befb0a05767e25ced316c9dfbb340e0308cd23db241e136`.
- Test native: `a03ba521c0a4f4cf788111a5eebbce583f75f028fb52a4c13a51ca94190b6a19` / `edbee4aabd0488e7ecb5bbb878288d1f8def7664b8bf3bc286488f0cbedb97c4`.
- Test wiki slug/value: `a009949416df26407e0a33e9866ea7b71d3e7bb7a30c7fe760b544c91224a47f` / `002495954a44e3c3e97db1ec64d9848587d6e0ef4b961e9a394917dc37e1aa3d`; `8b3aa328befb5ce17bb09e4a0d6c2361ad328413581060dd4355eeeacd3a83e8` / `f2b50c43dee659ec089afe7dce152b51a39bd2b6ea9473b93dda6ae7adecb655`.
- Test coordinate identity/value: `e91a8ddbea8f3569d6dc6492249e039fd6a7f9ba79fc43b242badbc12ccc254c` / `21890ea589cc918b9a6e0e5f2e6006fcbaa535a1482140f11f40599481ac0eb3`; `d33798a006ad64e7a4fc46b362e38548c6ae75da4432f20ef2e928f003cf2489` / `81af636949a8d4ec45f47e1e22256985eea59867f46a8b0095c44e864fbf5449`.
- Test selector: `22a75aad5aef02c4a5663ddb492c1e0421edf32f54510a84f852a935eeca1e7b` / `65b0eaa3d6a9f4d2de25f3a083a10aaf5776009671bebff6b4a0ade81694c1a0`.

## Deterministic final build

```sh
cd /Users/adrianzimmermann/Documents/shk/dataset2026
PYTHONPATH=scripts .venv/bin/python scripts/apply_area_choice_logprob_feature_gate.py --baseline runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/frozen_build/predictions.jsonl --responses runs/api_smoke/openrouter_muse_area_twelvesource_nodemo_test_20260813/responses/choice.responses.jsonl --feature answer_mean_margin --threshold 20.77343735098843 --output NEW_RUN/predictions.jsonl
PYTHONPATH=scripts .venv/bin/python scripts/create_submission_zip.py NEW_RUN/predictions.jsonl --output NEW_RUN/v22_submission.zip
PYTHONPATH=scripts .venv/bin/python scripts/validate_final_candidate.py NEW_RUN/predictions.jsonl --input official_release_20260808/test.jsonl --zip NEW_RUN/v22_submission.zip --report NEW_RUN/validation_report.json
```
