# Detector reruns and the analyses that read them

Everything in the paper that compares detectors, and every recomputation of the feature ensemble, is
produced here. Every detector run here writes one score per document, and the CAP computation and the later
analyses read those scores.

All analysis scripts resolve paths against the root of this package, so they run from any working
directory:

    python experiments/scripts/cap_cross_detector.py      # CAP Steps 1 to 3 for every detector (~5 s)
    python experiments/scripts/cap_step4_cross.py         # CAP Step 4 and score-length correlations (~1 min)
    python experiments/scripts/bootstrap_cap_table.py     # intervals for every CAP row (~1.5 min)
    python experiments/scripts/ood_common_rows.py         # every OOD detector on one shared row set (~1 min)
    python experiments/scripts/operating_points.py        # TPR at fixed FPR, threshold transfer (~5 s)
    python experiments/scripts/protocol_robustness.py     # caliper, matching order, stratified AUROC (~1 min)
    python experiments/scripts/recompute_syndet_ood.py    # the ensemble out of domain, one implementation (~15 s)
    python experiments/scripts/recompute_original_gen.py  # the reversed-length split (~15 s)
    python experiments/scripts/depth_evaluation.py        # rewrite depths 2 to 5 (~2 min)
    python experiments/scripts/inversion_zero_shot.py     # CAP Step 5 for two zero-shot detectors (~1 min)
    python experiments/scripts/generator_length_check.py  # length by generator, in and out of domain (~5 s)
    python experiments/scripts/make_paper_figures.py      # the two figures; needs matplotlib

They need only the packages in the top-level `requirements.txt` (plus matplotlib for the figures).
The three feature-extraction scripts read the cached, ported feature matrices in `results/` and
re-extract only with `--refresh`, which needs the environment `scripts/build_featenv.sh` builds.
Run on the shipped inputs, each script reproduces its shipped JSON file exactly, apart from the
recorded platform strings.

## Files

    scripts/binoculars_per_document.py   Binoculars, per-document scores. Scoring function copied from
                                         audit/scripts/binoculars_scale_ladder.py unchanged.
    scripts/detectgpt_per_document.py    DetectGPT, per-document scores, per-document seeding so a
                                         resumed or sharded run equals an uninterrupted one.
    scripts/fast_detectgpt_per_document.py
                                         Fast-DetectGPT, per-document scores. The analytic conditional
                                         probability curvature, transcribed from the authors' own
                                         get_sampling_discrepancy_analytic, so nothing is sampled and
                                         the CPU float32 rungs repeat without an accelerator.
    scripts/llm_judge_per_document.py    The LLM judge, per-document scores. The score is the model's
                                         probability of answering yes to a yes-or-no question, read off
                                         the first answer token, so nothing is sampled or parsed.
    scripts/stage_scores.py              Adds the metadata line CAP reads, and refuses to write if the
                                         AUROC recomputed from the scores disagrees with the summary.
    scripts/combine_shards.py            Merges sharded DetectGPT runs after checking that the shards
                                         share a configuration, have disjoint ids and cover the set.
    scripts/cap_cross_detector.py        CAP steps 1 to 3 for every score file, no retraining.
    scripts/run_detectors.sh             Re-runs every detector in results/raw/ with its recorded
                                         configuration, into results/rerun/.
    scripts/check_cap_table.py           Reads the CAP table out of the paper source and fails if any
                                         cell does not round to the value in cap_cross_detector.json.
    results/raw/<run>.json               Summary per run: configuration, environment, input digest.
    results/raw/<run>.jsonl              One line per document: id, score, label, domain, word_count.
    results/scores/<run>.jsonl           The same, with a leading metadata line for CAP.
    results/cap_cross_detector.json      The table in the paper, as written by the script.
    scripts/length_distribution.py       Word-count distributions for every released split, which the
                                         paper's scope statement quotes, plus a check that only the
                                         seed corpus respects the 200 to 1,000-word bound.
    results/length_distribution.json     What that script writes.
    scripts/bootstrap_cap_table.py       Bootstrap intervals for every row of the CAP table, on the full
                                         row set and on the Step 3 matched subset, plus paired intervals
                                         for the three comparisons the paper draws a conclusion from.
                                         In-domain rows resample components, not rows.
    results/bootstrap_cap_table.json     What that script writes.
    scripts/detector_scores.py           The shared reader: score files, word counts, the caliper rule and
                                         the length-stratified concordance, so every analysis below reads
                                         the same rows the same way.
    scripts/operating_points.py          What a threshold costs. TPR at fixed false-positive rates, and
                                         what happens to an in-domain threshold carried out of domain.
    results/operating_points.json        What that script writes.
    scripts/protocol_robustness.py       Whether CAP's own discretion changes its answer: the caliper
                                         width, the order rows are matched in, the subsample, and the
                                         rank-invariant replacement for the Step 2 residualization.
    results/protocol_robustness.json     What that script writes.
    scripts/cap_step4_cross.py           CAP Step 4 for every detector: per-domain length ratio against
                                         per-domain AUROC, on four domain observations, descriptive only.
    results/cap_step4_cross.json         What that script writes.
    scripts/syndet_features.py           The nineteen SynDet-Lite features in one implementation, ported
                                         from the extractors that wrote the released caches. The release
                                         holds three disagreeing implementations of these features; this
                                         is the one the trained model saw.
    scripts/verify_syndet_features.py    Checks that port against the released caches before anything is
                                         allowed to depend on it, feature by feature.
    results/verify_syndet_features.json  What that check found.
    scripts/recompute_syndet_ood.py      SynDet-Lite in domain and out of domain with that one
                                         implementation on both sides, which is the comparison the
                                         shipped number does not make.
    results/recompute_syndet_ood.json    What that script writes.
    results/ood_features_ported.jsonl    The extracted out-of-domain features, so the run above does not
                                         have to re-extract them.
    scripts/recompute_original_gen.py    The originally generated split, where the length relationship
                                         between the two classes is the reverse of the benchmark, under
                                         that same one implementation. The shipped number for this split
                                         came from a fourth implementation read through a scaler the
                                         published in-domain path does not use.
    results/recompute_original_gen.json  What that script writes.
    results/original_gen_features_ported.jsonl
                                         The extracted features for that split.
    scripts/ood_common_rows.py           Every out-of-domain detector on the row set the ported
                                         nineteen-feature model covers, each reported on its own rows and
                                         on the shared ones, so a difference of method is not read as a
                                         difference of rows.
    results/ood_common_rows.json         What that script writes.
    scripts/depth_evaluation.py          Detection at recursive generation depths 2 to 5. Those 1,156
                                         documents are in the master benchmark file and not in
                                         webmix_collapse_v5_train.jsonl, so no evaluation in the release
                                         covers them. Trains on the caches, scores the depth documents
                                         with the port, and reports word count alone on the same rows.
    results/depth_evaluation.json        What that script writes.
    results/depth_features_ported.jsonl  The extracted features for those documents.
    scripts/inversion_zero_shot.py       CAP Step 5 for Fast-DetectGPT and Binoculars at GPT-2 scale: the
                                         reversed-length split scored by detectors we did not build, beside
                                         the feature ensemble on the rows both scored.
    results/inversion_zero_shot.json     What that script writes. Its inputs are the two CPU runs
                                         results/raw/*_inversion.json(l), scored on
                                         derived/original_generation/original_gen_combined.jsonl, which
                                         tools/combine_original_generation.py builds from the two
                                         released files without changing any text.
    scripts/generator_length_check.py    Word counts by generator: how much each family shortens its seeds
                                         in domain, and the length gap and word-count AUROC for every
                                         released out-of-domain file, GPT-4o and GPT-4o-mini included.
    results/generator_length_check.json  What that script writes.
    scripts/build_featenv.sh             Builds the feature-extraction environment the four scripts
                                         above need. Separate from the pinned reproduction environment on
                                         purpose: the release pins no torch, transformers, spacy or
                                         sentence-transformers.

## Re-running a detector

`scripts/run_detectors.sh` re-runs every detector in `results/raw/` with the configuration it was
recorded with, and writes to `results/rerun/` so the recorded files stay untouched; compare the AUROC
in each new summary with the one in `results/raw/`. Runs with `_cpu` in the name are CPU float32 runs
with no sampling. Repeated on a second machine, `fast_detectgpt_gpt2_cpu` gave the same AUROC to every
digit and per-document scores within 2e-5 (`results/raw/fast_detectgpt_gpt2_cpu_repeat.json(l)`,
compared by `scripts/inversion_zero_shot.py`). The others were recorded on an accelerator and reproduce to
roughly 1e-5, a reduction-order difference rather than a configuration difference. DetectGPT samples
its perturbations, and each document's perturbations are seeded from `sha256(seed:id)`, so a sharded
or resumed run equals an uninterrupted one. The runners take any PyTorch device string through
`--device`; the run records list the device class only.
