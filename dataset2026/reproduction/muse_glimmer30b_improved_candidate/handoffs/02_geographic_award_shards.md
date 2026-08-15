# Unpromoted handoff: Muse v16 geographic award union

- System ID: `muse-v16-stock-support2-award-identity-geographic-union`
- Parent: `muse-v15-stock-support2-award-identity`
- Exact validation macro-F1: `0.6738358218233682`
- Parent validation macro-F1: `0.6737603572630015`
- Exact gain: `+0.0000754645603667`
- Award validation F1: `0.2468840762925304` (parent `0.2432995096751096`)
- Validation predictions: `rebuild_validation/predictions.jsonl`
- Validation predictions SHA-256: `25fcb6463dfd3e2106853b6cf05d9a0775872c724e3039b7da6077e15e6cd9d9`
- Test ZIP: **not built**. The platform security reviewer rejected sending unreleased test subjects to OpenRouter without destination-specific explicit approval. No test response file or ZIP was created.
- Promotion status: **unpromoted isolated checkpoint**. It is the highest completed validation candidate, but remains below the `0.70` research target and lacks the security-approved matching test build.
- Protected status: no active pointer, paper/PDF/source, v13/v15 artifact, `FINAL_CANDIDATE.md`, or existing candidate record was edited. Active-pointer SHA-256 remained `e385e568e1c8aaa4fb23d2d3ed52c5cd315eea415de6ebf67c4562640a2742b8`; protected v15 validation SHA-256 remained `24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5`.

## Frozen new method

The method was frozen in `../openrouter_muse_award_geographic_partition_train10_20260812/VALIDATION_METHOD_FREEZE.json` before validation calls:

1. Keep every parent prediction unchanged.
2. For each award, make four temperature-zero Muse Glimmer 30B calls covering disjoint geographic memory shards: Europe; Americas; Asia/Oceania; Africa/stateless/multinational.
3. Normalize and union all four shard outputs at min-count 1.
4. Union the aggregate with the parent's award prediction, retaining parent order first.

On released train, the predeclared union raised matching award F1 from `0.5700758697406565` to `0.5804668272218125`, while precision rose from `0.6601518622222848` to `0.6767791970098078` and recall rose from `0.6334745734965395` to `0.6490825589774832`.

## New model-call artifacts and hashes

| Split | Pack SHA-256 | Response SHA-256 |
|---|---|---|
| Train geographic award shards | `6478d9a26c7e85748e12c75bb768ab4597e641e4bd862f3b29e21545f89cf935` | `210f1f5bdc3acca17941b22a284a9fcc5361815a1e67fdfa17430d09cca37069` |
| Validation geographic award shards | `fa79a374ef496815a00f428f45a6e87f43f5be655fd0b7b73fe7ad80ecad9298` | `ca4fb6e29d021157d4fc5602a63e2b906ad538813d40f12c4d911bdc402f75bc` |
| Test geographic award shards | `321ae71c52174a19a0461194d66e8e0c211d78fae72919e905253a613b04d3d7` | not created; security approval required |

Inherited parent call hashes are preserved in `../candidate_muse_v15_stock_support2_award_identity_handoff_20260812/HANDOFF_REPORT.md` and are part of this system unchanged:

| Component | Train pack / response | Validation pack / response | Test pack / response |
|---|---|---|---|
| Stock support-2 | `baa567543f5d8e2006978161a3191def4d85e69a7727fba87cbbf8fb548f22ac` / `c7a4ff6d66b9003d3f5d44a8d7cfcdfb54960341d4fec5f50750c8a7676c7ef6` | `6cfdcafb52fafedc764593bf680bde704941ae3a214b76a9d3b9c2f2cf1d7076` / `546a27c057c96d3bae7f96ee4a826b0ada4ebc4b62a9d31c947d7a9f730ecec9` | `e37572d805813466eaf82ecd03622076ad68d9610ccbcc5bd8ae891c28c2de30` / `11f273e94a6c15f60a5c9fa2bee9b5131566e7c070a3f100d83b3cefcc9f3bb2` |
| Award identity pruning | `34f65e4838609b9fbbef3cd0ae7c0537d74d44640c5429e6708968c125062dda` / `68ab670a8ae35ea87e7735b1fe84d11ac27c35d09eaabf337bc0c6044eefd683` | `7e8b6473b87d2db8bdc0b637d06ad962422b5c166e25a12f92875a28d4fceedc` / `1b22669e5c60858cb44eb6221304e3b53e07e383519ce7ff63e1e9ccc0df1aec` | `c5ce8e32cf79ad242fa2a3a0b6e919d1337dbdd82228361ffee59c64d1d0dc8f` / `ae8c597267289d1ccdb43d456c08520e3d2d5b5f2bebc506a735d96e33acdb84` |

## Deterministic validation rebuild

From `dataset2026/`:

```bash
PYTHONPATH=scripts .venv/bin/python scripts/apply_frozen_relation_union.py \
  --base runs/api_smoke/candidate_muse_v15_stock_support2_award_identity_handoff_20260812/rebuild_validation/predictions.jsonl \
  --alternate runs/api_smoke/openrouter_muse_award_geographic_partition_validation_frozen_20260812/import_min1/geographic.responses/predictions.jsonl \
  --relation awardWonBy \
  --gold official_release_20260808/val.jsonl \
  --output-dir runs/api_smoke/candidate_muse_v16_award_geographic_union_handoff_20260812/rebuild_validation_clean
```

The expected prediction SHA-256 is `25fcb6463dfd3e2106853b6cf05d9a0775872c724e3039b7da6077e15e6cd9d9`.
