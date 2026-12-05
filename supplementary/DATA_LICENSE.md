# Which licence covers which file

The release has two licences because the human half of the benchmark was not written by us.

## CC BY 4.0, ours to license

* Everything in this package: the `webmix/` package, `tools/`, `tests/`, `audit/scripts/`,
  `experiments/scripts/`, and every document in it.
* Every synthetic document in the corpus, meaning every row with `is_synthetic: true`, at every
  generation depth, in `data/benchmark/`, `data/controlled_splits/`, `data/ood_v2/` and
  `data/original_generation/original_gen_synthetic.jsonl`.
* All provenance and evaluation metadata: `data/croissant.json`, `historical/provenance.json`,
  `RESULTS_MANIFEST.json`, the fold assignments, the feature caches and the per-document detector
  scores under `results/`, `historical/` and `experiments/results/`.

## ODC-BY, inherited from C4

* Every human document, meaning every row with `is_synthetic: false`. Those come from C4
  (https://huggingface.co/datasets/allenai/c4), a filtered snapshot of Common Crawl, and are released
  as extracted. The affected files are `data/seed/seed_corpus.jsonl`,
  `data/original_generation/original_gen_human.jsonl`, and the human rows inside every benchmark and
  contamination-split file.
* The out-of-domain human documents are sampled from AG News, Amazon Reviews, DBpedia and IMDb as
  distributed on HuggingFace, and keep whatever terms each of those carries.

We add no personal information and remove none; the documents are released as extracted, with
provenance metadata recording where each came from.
