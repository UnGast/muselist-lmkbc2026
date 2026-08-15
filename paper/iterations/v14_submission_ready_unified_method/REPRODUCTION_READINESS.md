# Reproduction readiness of the final MuseList system

The complete final system has been independently rebuilt from official task files and archived responses. The resulting 475-row predictions and deterministic ZIP are byte-identical to the submitted artifact; schema, input order, duplicate-object, and ZIP checks pass.

The implementation dependency graph is completely identified in `reproduction_candidate_manifest.json`. Each semantic component points to its input, canonical prompt pack, available archived model records or verified deterministic component, deterministic build command, train-selection evidence, validation output, and matching test artifact. The archived JSONL request packs—not prose paraphrases—are the canonical model-call specification.

The reproduction bundle contains every required archive and transformer, one archived-response driver, and a 2,917-call fresh-response manifest. The archived driver has passed from a new temporary output directory. A fresh hosted rerun records responses but does not currently assemble a new submission; it is a procedural stability audit rather than the basis for artifact certification.

Earlier paper iterations remain untouched in their own directories. The final ZIP received exact Codabench macro-F1 0.6699533713255102 (displayed 0.6700) as submission 890031. Downloaded relation aggregates for this final submission are preserved in the reproduction bundle; private row-level labels remain unavailable. Local replay proves the submitted artifact identity, while the hidden-label score remains external platform metadata.
