# Muse v20 Given-Name Award Consensus Handoff

- System ID: `muse-v20-v19-plus-award-given-name-first-token-shard-provider-consensus`
- Exact validation macro-F1: `0.6752971509544144`
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_validation_20260813/full_candidate.predictions.jsonl`
- Validation prediction SHA-256: `fee08b1eb140dfe3981cd13e4dd0456ce3b9414d2e4d0002ba61ef491b4baa99`
- Parent v19 SHA-256: `0b2dccb885df8dcbe528d4b86c192dc391f7cd405ea9dee11f0bd3477a72fb4e`
- Train award F1: `0.5747354148429296 -> 0.5849918250993398`; train additions: `6`.
- Validation award F1: `0.24788277473133022 -> 0.2496305433505567`; validation additions: `11`.
- Frozen policy: retain a normalized label only when reproduced in the same given-name/first-token shard by at least `2 / 3` pinned providers, conservatively identity-deduplicate against v19, then union.
- Train response SHA-256s: DeepInfra `7686623cd0ba0ae244273c9e9440605478714bcc13ec9a24075a840e2e982f08`; Together `7ac1135e681e7d1dab32b9af7f3c2e9bd423dcfc21063fc8c9688f1c8ab45010`; Fireworks `37332b102f350df2d4b38e6074aafa0c0febab5aed82d67434fe1258405c242f`.
- Validation response SHA-256s: DeepInfra `8991b0d86d9a8b262ae82c2e9c988b02d6b537de7f97bcb17fa1633a3de74909`; Together `e38d636456ae56de1ec2a743185ce42ff171b91eb0c28dd7ea4a29daa943dce7`; consolidated Fireworks `be9a4618ef78b9b5adc2d4909aee49498efd07cd38686b9dd22874a79d6c986f`.
- Deterministic validation build command: `PYTHONPATH=scripts .venv/bin/python scripts/replace_relation_component.py --base runs/api_smoke/openrouter_muse_award_dual_witness_fullpool_validation162_20260813/full_candidate.predictions.jsonl --component runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_validation_20260813/evaluation/predictions.jsonl --relation awardWonBy --gold official_release_20260808/val.jsonl --output <new-output-path>`.
- Test method evidence: all `120 / 120` pinned-provider calls completed cleanly. Against the latest complete v17 test parent, the frozen method retains `0` additions, so this v20 layer is a deterministic test no-op independent of the still-missing v18/v19 additions. Test pack SHA-256: `7439e116a1e22eb0ba2b2d427105de56b17e3e644026343c0da34e686dbbdeb6`; response SHA-256s: DeepInfra `c4ac494c8b4f5031e00ecc416da867215865c256fc7c85895f0a85fba0ea34bd`; Together `f6c9c056896575a98aa9bb8e88e15790aebe950c54ded86e7f477e4ec5532709`; Fireworks `1ea0f22a0351a69833e22ba5e6b4ac0360d324ce1af4bd2236babf207a7a8d60`.
- Matching test parent reconstruction is complete. The rich-15 test pool contains `131` non-base candidates; the unchanged v18 source-semantic provider consensus retains three, and the unchanged v19 dual-witness gate retains 20. The v20 given-name layer retains zero additional test labels.
- Test predictions: `dataset2026/runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_test_20260813/v20_test.predictions.jsonl`; SHA-256 `c8f1dfc86a5cfe1f2cfb15774d93db0c22ca26a2029178ad1b9f5285741de4f5`.
- Test ZIP: `dataset2026/runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_test_20260813/v20_submission.zip`; SHA-256 `cba2e0a025f6617fb63b70857f1b0d233d1b2deff96c93c1e9a6f185aa516a76`.
- Test gate: `475` rows in exact official input-key order, `475` unique keys, zero schema errors, zero duplicate-object rows, and `unzip -t` passes.
- Additional matching test call hashes: v18 full DeepInfra `30687d4a054db2f1eab9a93e93a51bb4bc4ea0dafc177d422c2566a640b3b610`, accepted-six Together `bda0a93ac91b1c6737324a08640ea4dab31288c7b50df993faa383f9b2c70b44`, Fireworks `7b1206825717639bd0fee1282bfd87b1aae8e8901b16c2d5553f1c5e054b0843`; v19 consolidated edition `30b90fbf99932e2c97bec33e0047cbd972ef2813ac15cc5cb26e52010ba27ec4`, reverse `30e89544ae6789543ff4ac7f7dc52d6c497846670532dc66469a631349b993a1`.
- Promotion status: preserved unpromoted high-water; below `0.70`; active/paper pointers unchanged.
