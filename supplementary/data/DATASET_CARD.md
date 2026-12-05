---
license:
- cc-by-4.0
- odc-by
task_categories:
- text-classification
language:
- en
tags:
- synthetic-text-detection
- model-collapse
- benchmark
- spurious-correlation
- length-confound
pretty_name: WebMix-Collapse
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: full
    path: benchmark/webmix_collapse_v5_master.jsonl
  - split: train_pool
    path: benchmark/webmix_collapse_v5_train.jsonl
- config_name: contamination
  data_files:
  - split: clean
    path: controlled_splits/webmix_collapse_clean.jsonl
  - split: pct5
    path: controlled_splits/webmix_collapse_5pct.jsonl
  - split: pct10
    path: controlled_splits/webmix_collapse_10pct.jsonl
  - split: pct20
    path: controlled_splits/webmix_collapse_20pct.jsonl
  - split: pct40
    path: controlled_splits/webmix_collapse_40pct.jsonl
  - split: pct60
    path: controlled_splits/webmix_collapse_60pct.jsonl
- config_name: ood
  data_files:
  - split: large_benchmark
    path: ood_v2/ood_large_benchmark.jsonl
  - split: qwen3b
    path: ood_v2/ood_eval_qwen3b.jsonl
  - split: llama8b
    path: ood_v2/ood_eval_llama8b.jsonl
  - split: gpt4o
    path: ood_v2/ood_eval_gpt4o.jsonl
  - split: gpt4o_mini
    path: ood_v2/ood_eval_gpt4o_mini.jsonl
- config_name: original_generation
  data_files:
  - split: human
    path: original_generation/original_gen_human.jsonl
  - split: synthetic
    path: original_generation/original_gen_synthetic.jsonl
---

# WebMix-Collapse

A benchmark of model rewrites of English web documents, built to measure **how much of a synthetic-text
detector's apparent accuracy is document length** rather than machine-generated content.

This repository is the anonymous artifact release accompanying a paper under double-blind review. It is
released now so that the data can be inspected independently of the submission.

## Why this dataset exists

Rewrite-based detection benchmarks report high in-domain accuracy, and on this corpus most of it is
length. A word-count-only baseline reaches AUROC 0.942 where a 19-feature statistical ensemble reaches
0.987 -- 91% of the ensemble's above-chance signal, for a total gain of 0.045. The dataset ships the
splits needed to reproduce that decomposition, including a **reversed-length split** in which human
documents are the shorter class and the same ensemble does not merely degrade but *inverts* to 0.289.

If you evaluate a detector on this data, report a length-only baseline on the same rows.

## Composition

Measured from `benchmark/webmix_collapse_v5_master.jsonl`:

| | rows |
|---|---|
| total | 10,668 |
| human | 5,298 |
| synthetic | 5,370 |

By recursion depth (`generation`): 0 → 5,298 · 1 → 4,214 · 2 → 296 · 3 → 287 · 4 → 287 · 5 → 286.

Generation 0 is human web text. Generation 1 is a single rewrite of a seed document. Generations 2-5 are
recursive rewrites of a rewrite, one rewriter model per depth, over **100 seed documents** -- so depth and
rewriter identity are not independent at depths 2-5, and results across depth should not be read as a
pure depth effect.

Generator models (`model` field):

| model | rows |
|---|---|
| llama-3.1-8b | 3,619 |
| gemma2:2b | 617 |
| qwen2.5:3b | 325 |
| llama3.2:3b | 317 |
| DeepSeek-R1 | 245 |
| Llama-4-Maverick-17B-128E-Instruct | 70 |
| Meta-Llama-3.3-70B-Instruct | 42 |
| phi3:mini | 38 |
| qwen2.5:1.5b | 35 |
| llama-3.1-8b-instant | 31 |
| llama3.2:1b | 31 |

Serving backends (`source`): `c4` (human seeds), `ollama` (local), `sambanova`, `groq`.

## Files

`DATA_FILES.md` lists every file with row counts, human/synthetic breakdown, and its role in the paper,
including the schema defects that the strict reader rejects. `croissant.json` is the machine-readable
schema and declares SHA-256 digests for 20 of the files.

| directory | contents |
|---|---|
| `benchmark/` | full corpus (generations 0-5) and the generation-1-only in-domain pool |
| `controlled_splits/` | six contamination ratios, 0% to 60% |
| `ood_v2/` | out-of-domain sets: the three-generator set the paper's detector sweep uses, and four single-generator sets (Qwen2.5-3B, Llama-3.1-8B, GPT-4o-mini, GPT-4o) |
| `original_generation/` | prompt-conditioned generations (not rewrites), the reversed-length regime |
| `seed/` | the human seed corpus the rewrites derive from |
| `lineage/` | parent/child provenance records |

## Fields

`id`, `text`, `is_synthetic`, `generation`, `model`, `split`, and where applicable `word_count`,
`domain`, `source`, `contamination_level`, `seed_id`, `parent_id`. Field presence is **not uniform**
across rows: 1,532 of 10,668 rows carry `seed_id`, and 7,676 rows carry only
`generation`/`id`/`is_synthetic`/`model`/`split`/`text`. Read with a schema that tolerates absent keys.

## Known limitations

- **Length is confounded with class by construction**, because rewrites are shorter than their seeds.
  That is the object of study, not a defect to be silently corrected -- but it means naive detector
  benchmarking on this data measures length.
- **Depth is confounded with rewriter identity** at generations 2-5 (see Composition).
- 24 rows in the master file fail the strict schema reader; `DATA_FILES.md` documents which and why.
- The `ood_v2/ood_multigen_*.jsonl` files are duplicate views of the synthetic halves of the
  corresponding `ood_eval_*` files and carry no `id`. They are retained for byte-level reproducibility
  of the published release, not for evaluation.
- English only; web-domain only.

## Licensing and attribution

The release is **dual-licensed**, because the human half of the benchmark was not written by us.

* **CC BY 4.0** covers everything that is ours: every synthetic document (`is_synthetic: true`, all
  depths), the splits, the annotations and all provenance and evaluation metadata including
  `croissant.json`.
* **ODC-BY 1.0** covers every human document (`is_synthetic: false`). Those are extracted from the
  **C4** corpus (a filtered Common Crawl snapshot), itself ODC-BY; C4's terms and Common Crawl's terms
  of use apply to that portion, and this release asserts no new rights over it.

`DATA_FILES.md` states which files fall on which side.

Synthetic documents are model outputs and remain subject to their generators' terms:

- **Built with Llama.** Documents generated by Llama models are subject to the
  [Llama Community License](https://www.llama.com/llama3_3/license/).
- Gemma outputs are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- Qwen, Phi-3 and DeepSeek-R1 outputs are subject to their respective model licenses.
- Documents served via third-party APIs (`sambanova`, `groq`) are additionally subject to those
  providers' terms.

## Intended use and misuse

Intended for research on detection-benchmark validity, spurious correlations in text classification, and
recursive-generation ("model collapse") effects. **Not** intended for training or validating a deployed
synthetic-text detector: a detector tuned on this corpus will learn length, and the reversed-length split
shows what happens when that assumption breaks. Do not use detector scores from this data to make
consequential judgments about a person's authorship.

## Citation

The accompanying paper is under double-blind review; a citation will be added here once it can be given
without breaking anonymity. Until then, cite this repository by URL.
