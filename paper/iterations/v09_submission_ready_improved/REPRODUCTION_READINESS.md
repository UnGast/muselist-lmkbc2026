# Reproduction readiness of the improved candidate

The complete improved candidate has been independently rebuilt from official task files and archived responses. The resulting 475-row predictions and deterministic ZIP are byte-identical to the preserved candidate; schema, input order, duplicate-object, and ZIP checks pass.

The scientific lineage is completely identified in `reproduction_candidate_manifest.json`. Each semantic stage points to a handoff containing its exact parent, canonical prompt pack, available archived model records or verified deterministic component, deterministic build command, train-selection evidence, validation output, and matching test artifact. The archived JSONL request packs—not prose paraphrases—are the canonical model-call specification.

The new reproduction bundle contains the ten stage archives, every required transformer, one archived-response driver, and a 2,917-call fresh-inference manifest. The archived driver has passed from a new temporary output directory. A fresh hosted rerun is procedural rather than byte-deterministic and is not used to certify the historical score.

The old submission remains untouched in `../v07_v15_scored_singleblind`. Its Codabench score is 0.6663. The improved test ZIP is unscored, so 0.6663 must never be presented as its result.
