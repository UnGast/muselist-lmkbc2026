# Reproduction readiness of the improved candidate

The final border-stage artifact has been independently rebuilt from its frozen parent and archived responses. The resulting 475-row predictions and deterministic ZIP are byte-identical to the preserved candidate; schema, input order, duplicate-object, and ZIP checks pass.

The scientific lineage is completely identified in `reproduction_candidate_manifest.json`. Each semantic stage points to a handoff containing its exact parent, prompt pack, raw responses, deterministic build command, train-selection evidence, validation output, and matching test artifact. The archived JSONL request packs—not prose paraphrases—are the canonical model-call specification.

The current public `v1.0.3` release still reproduces only the scored ancestor. Therefore the improved paper must remain a candidate draft until the ten listed stage archives and a unified archived-replay/fresh-call driver are copied into a new immutable public release and tested from a clean checkout. The paper must not claim that `v1.0.3` already reproduces validation 0.6915988247.

The old submission remains untouched in `../v07_v15_scored_singleblind`. Its Codabench score is 0.6663. The improved test ZIP is unscored, so 0.6663 must never be presented as its result.
