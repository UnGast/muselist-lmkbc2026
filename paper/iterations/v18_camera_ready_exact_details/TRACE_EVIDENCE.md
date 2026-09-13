# Verified final-system row traces

Scope: companion to `verified_traces.tex`, checked against local public-release archives and original parser/transformer code. Only these two new files were authored. No model calls, experiments, label-based selection, prediction edits, or repairs were made. Python verification used `PYTHONDONTWRITEBYTECODE=1` and in-memory parser/assembly calls; it did not run the writing replay entry points. A whole-repository replay was not rerun for this sidecar.

Verification completed: all 475 core rows reconstructed in memory equal `B/outputs/predictions.jsonl`; continuing through `L` produces the exact frozen test ancestor SHA-256 `c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182`. All six subject keys occur exactly once in each of the ten final-stage checkpoints. Numeric features were recomputed from archived completion log probabilities with the original functions. The TeX fragment has exactly six subsections and balanced quote environments; it was not compiled separately, to avoid creating files beyond the two authorized deliverables.

All paths below are relative to repository root `/Users/adrianzimmermann/Documents/shk/release/muselist-lmkbc2026`. JSONL line numbers are one-based; request IDs and exact subject/relation keys are stronger locators than the response metadata's relation-local row indices.

## Evidence roots and full arrays

The following aliases expand literally (not to the historical absolute paths sometimes embedded in reports):

- `I` = `dataset2026/official_release_20260808/test.jsonl`
- `B` = `dataset2026/reproduction/muse_glimmer30b_august_v8/archived/test`
- `A` = `dataset2026/reproduction/muse_glimmer30b_improved_candidate/archived_runs`
- `C` = `dataset2026/reproduction/muse_glimmer30b_improved_candidate/checkpoints/test`
- `R` = `dataset2026/runs/api_smoke`
- `S` = `dataset2026/scripts`
- `L` = `paper/iterations/v07_v15_scored_singleblind/reconstruct_v15_from_archives.py`

`I` SHA-256: `67c31c8388c585634df55500612f522ad42da6735d4c89eb59a9ef5a39f043f1`.
`C/10_reciprocal_border_verification.jsonl` SHA-256: `325c296a92d57264c2cd7fd4db8816a8d116c0a6b4a51ffef8abef644a2d4e3c`.
Both hashes were recomputed. Every selected official row has `ObjectEntities: []`; these are task placeholders, not gold labels. No correctness, TP/FP, or per-row test score is asserted.

| Subject | Relation | Line in I, B/outputs/predictions.jsonl, and every C checkpoint | Complete final ObjectEntities |
| --- | --- | ---: | --- |
| Sydney Peace Prize | awardWonBy | 205 | `["Adolfo Pérez Esquivel", "Mairead Maguire", "Malala Yousafzai", "Desmond Tutu"]` |
| TORM | companyTradesAtStockExchange | 209 | `["Nasdaq Copenhagen", "New York Stock Exchange"]` |
| Zambia | countryLandBordersCountry | 373 | `["Angola", "Botswana", "Democratic Republic of the Congo", "Malawi", "Namibia", "Tanzania", "Zimbabwe", "Mozambique"]` |
| Niutao | hasArea | 1 | `["2.99"]` |
| Pitt Stadium in Pennsylvania | hasCapacity | 101 | `["78000"]` |
| Ad Gerritsen | personHasCityOfDeath | 376 | `["Amsterdam"]` |

Full complete-system stage files, in order:

1. `B/outputs/predictions.jsonl` (core capacity self-adjudication output).
2. Core ticker replacement, residual rounds 1/2, minimal syntax consensus, dedicated-list replacement: `L` functions `apply_stock`, `apply_residual`, `apply_minimal_consensus`, `apply_v15`, using its exact `RESPONSES` mapping. These were called in memory, not treated as new experiments.
3. `C/01_secondary_listing_and_identity.jsonl`
4. `C/02_geographic_award_shards.jsonl`
5. `C/03_coordinate_capacity_surfaces.jsonl`
6. `C/04_source_semantic_award_consensus.jsonl`
7. `C/05_dual_witness_award_gate.jsonl`
8. `C/06_given_name_award_consensus.jsonl`
9. `C/07_capacity_confidence_gate.jsonl`
10. `C/08_twelve_surface_area_choice.jsonl`
11. `C/09_order_robust_capacity_choice.jsonl`
12. `C/10_reciprocal_border_verification.jsonl`

The authoritative stage wiring and fixed thresholds are in `dataset2026/reproduction/muse_glimmer30b_improved_candidate/reproduce_improved_submission.sh`. Original core assembly is in `S/run_fresh_muse_pipeline.py`, `S/run_fresh_muse_v5_pipeline.py`, `S/run_fresh_muse_v6_pipeline.py`, `S/run_fresh_muse_v7_pipeline.py`, and `S/run_fresh_muse_v8_pipeline.py`. The final TeX is an input fragment with exactly six subsections; it uses the appendix's existing `xurl` support and has no document wrapper or section numbering assumptions.

## Award: complete Sydney Peace Prize row

The sequence below was computed with the actual core assembly functions and `L`, then compared with the archived complete-system checkpoints. Name counts alone are insufficient; the ordered arrays above and stage transitions below are the evidence.

| Stage | Exact evidence | Parsed effect / complete row size |
| --- | --- | --- |
| Four recall frames | `B/responses/award.responses.jsonl`, lines 25–28; `B/packs/award_long_precise_4frame.pack.jsonl`, subject key | All four raw object lists empty; size 0 |
| Three recipient-year frames | `B/responses/award_year.responses.jsonl`, lines 19–21; matching `B/packs/award_year.pack.jsonl` | All `Candidates: []`; size 0 |
| Five temporal frames | `B/responses/award_era.responses.jsonl`, lines 31–35; matching `B/packs/award_era.pack.jsonl` | First four empty; `2010_present` emits Adolfo Pérez Esquivel, generated year 2010; size 1 |
| Residual 1 | `R/openrouter_muse_assistant_prefill_award_residual_test_20260812/residual.responses.jsonl`, line 7 | Empty continuation; size 1 |
| Residual 2 | `R/openrouter_muse_assistant_prefill_award_residual_round2_test_20260812/residual.responses.jsonl`, line 7 | Parses `[Adolfo Pérez Esquivel, Mairead Maguire, Malala Yousafzai]`; union size 3 |
| Minimal syntax | `R/openrouter_muse_assistant_prefill_award_minimal_test_20260812/prefill.responses.jsonl`, lines 19–21 | No name reaches two parsed syntax sources; size 3 |
| Dedicated-list identity | `R/openrouter_muse_award_wikipedia_list_test_20260812/slugs.responses.jsonl`, line 7; corresponding `ledger.responses.jsonl` has no Sydney row | Empty raw slug, `parse_slug` returns empty; no eligible table replacement; size 3 |
| Identity prune | `A/openrouter_muse_award_within_row_identity_test_20260812/identity.responses.jsonl`, line 7 | `duplicate_index_groups: []`; `C/01...`, size 3 |
| Geographic shards | `A/openrouter_muse_award_geographic_partition_test_frozen_20260812/geographic.responses.retry_clean.jsonl`, lines 25–28; component `import_min1_retry_clean/geographic.responses.retry_clean/predictions.jsonl` | Europe empty, Americas and Asia/Oceania raw empty, Africa/stateless emits Desmond Tutu; `C/02...`, size 4 |
| Source-semantic gate | `A/openrouter_muse_award_source_semantic_roundtrip_test_20260813/test.deepinfra.responses.jsonl`, lines 98–118; `test.together.responses.jsonl`, `test.fireworks.responses.jsonl` | DeepInfra has 21 Sydney candidate rows, none passes `qualifies`; the other two files have no Sydney rows. No accepted addition; `C/04...`, size 4 |
| Dual witnesses | `A/openrouter_muse_award_dual_witness_fullpool_test131_20260813/edition.consolidated.responses.jsonl` and `reverse.consolidated.responses.jsonl`, exact Sydney key | None of the 21 candidates passes both families; `C/05...`, size 4 |
| Given-name shards | `A/openrouter_muse_award_given_name_partition_provider_consensus_test_20260813/given.deepinfra.responses.jsonl`, `given.together.responses.jsonl`, `given.fireworks.responses.jsonl`, each lines 25–28; `final_v20_component/predictions.jsonl` | All 12 raw continuations empty; `C/06...`, size 4 |
| Remaining stages | `C/07...` through `C/10...`, line 205 | Award row unchanged, complete size 4 |

Important parser evidence: `S/evaluate_muse_assistant_prefill_award.py:parse` parses the minimal wikitext response as 20 names, TSV as `["Denis Mukwege"]`, and the malformed JSON response as `["{", ":", ": ["]`. The latter text visibly contains names but lacks a closing object brace. It is **not** parsed as those names. The two-source aggregation in `L:apply_minimal_consensus` therefore adds nothing. Do not silently repair the JSON or claim semantic overlap was accepted. Full raw and parsed arrays are also at `R/openrouter_muse_assistant_prefill_award_minimal_test_20260812/prefill.parsed.responses.jsonl`, lines 19–21.

Rejected dual witness example: `The International Campaign to Abolish Nuclear Weapons`, IDs `award-dual-edition-0106-{0,1,2}` and `award-dual-reverse-0106-{0,1,2}` in the consolidated files. `edition_accepts` returns `(True, '2017')`; `reverse_accepts` returns `(False, 1)`. The gate does not add it. These are generated statements, not verified award facts.

Gate code: `S/apply_award_source_semantic_provider_consensus.py:qualifies` (verified flag, edition/source semantics, reverse recipient, cross-provider support), `S/apply_award_dual_witness_full_pool.py:edition_accepts` and `reverse_accepts`, and `L:apply_v15` (qualifying `List_of_` slug AND at least 50 unique table recipients). No valid dedicated-list replacement is being hidden by showing only additions.

## Stock: TORM

- Direct: `B/responses/nonaward.responses.jsonl`, line 99, ID `source-direct-001-00-companyTradesAtStockExchange-TORM`, raw `["Nasdaq Copenhagen"]`. Exact demonstrations/payload: `B/packs/source_direct.pack.jsonl`, same ID; five demos are Farfetch, McColl's, Bangladesh Cement Manufacturers Association, West Japan Railway Company, Chubu Electric Power.
- RDF: `B/responses/stock_rdf.responses.jsonl`, line 1, ID `00001-000-companyTradesAtStockExchange-rdf-TORM`, also Copenhagen. `S/run_fresh_muse_v7_pipeline.py:assemble` uses RDF only if the preceding stock row is empty. Thus the archived call exists but the fallback is not applied here.
- Ticker: `R/openrouter_muse_stock_ticker_prefix_test_20260811/ticker_prefix.merged.responses.jsonl`, line 1, ID `stock-listing-code-001-00-ticker_prefix`, Copenhagen. `L:apply_stock` replaces the full stock component; this row stays identical.
- Secondary: `A/openrouter_muse_stock_secondary_listings_test_20260812/secondary.responses.jsonl`, lines 1–3, IDs `stock-secondary-001-{annual_report,market_data,security_master}`; matching `secondary.pack.jsonl`. Excluded exchange is Copenhagen. Annual report gives `[]`; the other two give NYSE. Final component: same directory, `frozen_support2_evaluation/union_min2.predictions.jsonl`.
- `C/01...` through `C/10...`, line 209, retain the exact two-element final array. Support is 2/3, not unanimity; no test exchange membership claim is made.

## Borders: Zambia

- Direct: `B/responses/nonaward.responses.jsonl`, line 263, ID `source-direct-065-00-countryLandBordersCountry-Zambia`; matching `B/packs/source_direct.pack.jsonl`. Five demos: Sierra Leone, New Zealand, Germany, Niger, Liberia. Complete seven-element raw array is the final eight-element array above minus its last element.
- `B/outputs/predictions.jsonl` and every `C/01...`–`C/09...`, line 373, preserve that array.
- Reverse-edge evidence: `C/09_order_robust_capacity_choice.jsonl`, line 311, Mozambique array `["Eswatini", "Malawi", "South Africa", "Tanzania", "Zambia", "Zimbabwe"]`; Mozambique and Zambia both occur in `I`.
- Verifier: `A/openrouter_muse_border_pair_verifier_test_20260814/pairs.pack.jsonl` and `pairs.responses.jsonl`, response lines 19–21, IDs `border-pair-006-{0-political_boundary_editor,1-physical_cartographer,2-legal_geography_auditor}`. Each raw answer is `{"decision":"BORDER"}`.
- `S/apply_unanimous_border_pair_gate.py:parse` and its `accepted` set require exactly three strict BORDER decisions; `C/10...`, line 373, appends only Mozambique. No geographical lookup or hidden labels were used for this example.

## Area: Niutao

- Direct: `B/responses/nonaward.responses.jsonl`, line 266, ID `relevant_diverse-direct-001-00-hasArea-Niutao`; matching `B/packs/relevant_diverse_direct.pack.jsonl`. Demonstrations: Wellington Island, Mangareva, Israel, Nantucket, Nigeria. Raw and parsed array `["2.5"]`.
- All core transformations and `C/01...`–`C/07...`, line 1, preserve 2.5.
- Set `N = A/openrouter_muse_area_twelvesource_nodemo_test_20260813`. `N/pool/predictions.report.json` is the **authoritative twelve-source membership and order**, tolerance 0.05. Its twelve contributing source rows for Niutao are:

| Source path under N unless otherwise stated | Parsed Niutao values |
| --- | --- |
| `components/temporal/temporal_semantics.predictions.jsonl` | `["2.5"]` |
| `components/geometry/bounding_box.predictions.jsonl` | `["2.07"]` |
| `components/geometry/shoreline_shape.predictions.jsonl` | `["2.5"]` |
| `components/geometry/survey_ledger.predictions.jsonl` | `["2.99"]` |
| `components/prefill/gazetteer_km2.predictions.jsonl` | `[]` |
| `components/prefill/infobox_km2.predictions.jsonl` | `["2.99"]` |
| `A/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/frozen_build/predictions.jsonl` (core area carried through) | `["2.5"]` |
| `components/wiki/predictions.jsonl` | `[]` |
| `components/native/sqmi.predictions.jsonl` | `[]` |
| `components/native/acre.predictions.jsonl` | `[]` |
| `components/native/hectare.predictions.jsonl` | `[]` |
| `components/coordinate/coordinate_area_record.predictions.jsonl` | `["2.99"]` |

`N/components/prefill/rdf_quantity.predictions.jsonl` exists and contains 2.99 but is **not** one of the twelve sources listed in the frozen pool report. Do not add it to the method by counting every archived component.

- Full candidate array: `N/pool/predictions.jsonl`, line 1, `["2.5","2.07","2.99"]`; exact no-demo choice payload: `N/packs/choice.pack.jsonl`, ID `area-candidate-choice-001`.
- Raw answer: `N/responses/choice.responses.jsonl`, line 1, `["2.99"]`. Actual `S/crossfit_logprob_abstention.py:answer_token_features` gives `answer_mean_margin = 21.5625`; `S/evaluate_capacity_choice_logprob_gate.py:strict_choice` gives `["2.99"]`.
- `S/apply_area_choice_logprob_feature_gate.py` applies the frozen threshold 20.77343735098843; `C/08...`–`C/10...`, line 1, contain only 2.99. This is an accepted change, not evidence of hidden-label improvement.

## Capacity: Pitt Stadium in Pennsylvania

- Direct: `B/responses/nonaward.responses.jsonl`, line 1, ID `source-direct-001-00-hasCapacity-Pitt Stadium in Pennsylvania`, raw `["78000"]`; matching `B/packs/source_direct.pack.jsonl`.
- Counter: `B/responses/capacity_counter.responses.jsonl`, ID `hasCapacity-001-01-counter_anchor`, raw `["78000"]` with `untrusted_draft: ["78000"]`. `S/run_fresh_muse_v5_pipeline.py:assemble_v5` preserves the singleton union.
- Reasoning candidates: `B/components/capacity_reasoning_candidates.jsonl`, subject key, `["78000","56000"]`. Self-choice: `B/responses/capacity_self_choice.responses.jsonl`, ID `00001-000-hasCapacity-choice-Pitt Stadium in Pennsylvania`, same candidate_values, raw `["78000"]`; matching `B/packs/capacity_self_choice.pack.jsonl`. `S/run_fresh_muse_v8_pipeline.py:reasoning_candidates`, `strict_choice_values`, and `assemble` establish this conditional branch.
- `B/outputs/predictions.jsonl`, core lineage, `C/01...`, `C/02...` all contain `["78000"]` at line 101.
- Coordinate folder: `A/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813`. `coordinates.responses.jsonl`, line 1, returns latitude 40.4444, longitude -79.9569. `original_capacity.responses.jsonl`, line 1, gives `["56000"]`; `surfaces.responses.jsonl`, lines 1–2, map-linked and geocoded-facility variants also give `["56000"]`. Matching exact requests are in `coordinates.pack.jsonl`, `original_capacity.pack.jsonl`, `surfaces.pack.jsonl`.
- `S/evaluate_muse_capacity_coordinate_surfaces.py`, policy `support1_union`, unions **surface values with each other**, then assigns `c['ObjectEntities'] = choices` if nonempty. It does not union with the previous row. Therefore `C/03...`–`C/06...`, line 101, are `["56000"]`.
- Set `Q = A/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813`. `Q/source_pool/report.json` lists the thirteen source artifacts (reasoning alternatives, self-choice, and type-prior components); this is a separate pool, not thirteen coordinate calls. `Q/choice/pack.jsonl` and `Q/choice/responses.jsonl`, line 1, ID `capacity-coordinate-choice-001`, contain exact pool `["78000","56000","35000","1925","1999","10000","5000","20000","10300"]`. Do not remove 1925 or 1999 as a prose-level repair.
- Original strict choice = `["78000"]`. Recomputed `decision_logprob = -4.768370445162873e-07`, satisfying -0.0001. `S/apply_capacity_choice_logprob_gate.py` changes line 101 in `C/07...` back to 78000; `C/08...` preserves it.
- Rotation folder: `A/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814`; `pack/rotated.pack.jsonl` and `responses/rotated.responses.jsonl`, first two records, IDs `capacity-coordinate-choice-001-rotation-1` and `-rotation-2`. They are one-position and two-position left rotations of the complete pool. Choices/margins, recomputed using the actual feature function:

| Order | Strict choice | answer_mean_margin | Qualifies at 22.4921875 |
| --- | --- | ---: | --- |
| Original | 78000 | 22.78125 | yes |
| Rotation 1 | 56000 | 23.1875 | yes |
| Rotation 2 | 78000 | 23.1875 | yes |

`S/apply_rotated_choice_margin_gate.py` calls `S/evaluate_area_rotated_margin_crossfit.py:apply`. Unique largest support wins; required minimum support is 1, not unanimity. Here the support counts are 2 versus 1, so `C/09...` preserves 78000. Border stage `C/10...` also preserves it.

## Death locality: Ad Gerritsen

- `B/responses/nonaward.responses.jsonl`, line 366, ID `relevant_diverse-direct-001-00-personHasCityOfDeath-Ad Gerritsen`; exact matching request in `B/packs/relevant_diverse_direct.pack.jsonl`. Demo metadata lists Harald Gerlach, Marianna Rumjantseva, Peter Eisenberg, Hariton Pushwagner, Konrad Rufus Müller, in that order.
- Raw JSON: `{"ObjectEntities": ["Amsterdam"]}`. Core parsing/assembly: `S/run_fresh_muse_pipeline.py`; archived `B/outputs/predictions.jsonl`, line 376, is `["Amsterdam"]`.
- None of the later relation-restricted transformations targets death locality. All ten `C` checkpoint rows at line 376 remain identical. No death profile, reverse-city, or living-status experimental gate is part of this trace.

## Accuracy issues for the parent editor

1. Sections 17 and 20.2 of the v16 supplement mix core and final-system examples. Start each trace with the official empty input, not a generated prediction. Pitt's actual chain includes 78000 → 56000 → 78000.
2. TORM annual-report output is empty. Only market-data and security-master support NYSE; avoid wording implying all three propose it.
3. Pitt rotations are not unanimous; the middle rotation chooses 56000 and clears the threshold. General order gate permits a unique winner with support one.
4. Coordinate surface `support1_union` replaces a nonempty prior row. Calling this simply an append to the prior prediction changes the method.
5. A four-name Sydney output can be printed in full, but it must be called the emitted roster, not a verified or exhaustive real-world recipient list. Malformed minimal JSON produces fragments; source-semantic provider files do not contain three calls per Sydney candidate. No-op stages must not be described as successful independent verification of its retained names.
6. Twelve-source area membership is defined by the frozen report: RDF quantity is archived but excluded. Niutao 2.5 → 2.99 is verifiable from public test artifacts without claiming it is correct.
7. Nerses Bedros XIX Tarmouni is not in the official test input; the v16 death paragraph labels a non-test example as test. Ad Gerritsen is genuinely test. Zambia gives a complete changed test border example, avoiding the incomplete Russia validation stage chain.
8. No per-row gold comparison is included. All six traces are test-only; even seemingly familiar geography, dates, and award affiliations remain model outputs here. Platform aggregate scoring cannot establish a particular test row's correctness.
