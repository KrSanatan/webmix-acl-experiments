# Verification re-runs of the imported runners

These two files were produced during the audit, by running the imported runners through
`audit/run_imported_runner.py` on eight CPU cores. They are not the values the paper reports.
They are here so the determinism claims made elsewhere in this artifact can be checked by diffing
rather than taken on trust.

`contamination_robustness/contamination_robustness.json` is identical to
`audit/results/contamination/contamination_robustness.json` in every field. That is what the
`local_cpu_reproduced` status on the shipped file means, and it is now checked rather than asserted.

`stratified_oof/stratified_oof.json` is not identical to
`audit/results/stratified/stratified_oof_by_contamination_and_model.json`, and the reason is
in the script. It intersects the five feature caches into an unordered set and builds its table by
iterating it, so the row order depends on Python's per-process string hashing, which changes which
seed groups land in which fold and which rows the XGBoost subsample draw takes. Six runs gave a
pooled out-of-fold AUROC between 0.9884 and 0.9887. The shipped 0.9885 sits inside that spread, so
the file is consistent with the script, unlike `historical/results/ablation_results.json`. Cells
resting on few documents move further: the Phi3-Mini row spans 0.011 and the 5%-contamination cell,
which has 10 synthetic documents, spans 0.018. The ranking the paper reads off that table is the same
in every run.

The file here is a run with `PYTHONHASHSEED` pinned to 0, which the wrapper now does by default;
repeated runs under that setting agree to the last digit. The script itself is left byte-identical
because its digest in `historical/provenance.json` is what makes it auditable, so the fix belongs in
the wrapper. Pass `--hash-seed random` to reproduce the variation instead of suppressing it.
