# Reference results from the author's Mac (6 Dec 2026)

Produced with the pinned environment (Python 3.11, numpy 1.26.4, torch 2.5.1, transformers 4.46.3, xgboost 2.1.4),
CPU only. Use these to check that another machine reproduces the same numbers.

| File | Experiment | Status |
|---|---|---|
| exp0_pipeline_audit.json | Exp 0, pipeline audit | full run |
| exp3_length_attribution.json | Exp 3, length-attributable AUROC | full run |
| theory_transport.json | transport prediction of the reversed split | full run |
| theory_attractor.json | length-attractor fit and depth prediction | full run |
| exp5_prevalence_bias.json | Exp 5, prevalence-estimation bias | full run |
| exp1_formatting_vs_length.json | Exp 1, stage A only (surface cues) | stage B (re-scoring) not run here |
| exp4_more_detectors_limit300.json | Exp 4, RADAR + GPT-2 statistics, in-domain subsample of 300 | subsample run (full run on the other machine) |

Exp 2 (prompt sweep) was only smoke-tested here (5 sources), so no reference file is included.
