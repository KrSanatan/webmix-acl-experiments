# WebMix-Collapse released data

Every JSONL file under this directory is byte-identical to the benchmark as released. `croissant.json`
declares a SHA-256 digest for 20 of them, and the package was assembled only after every one of
those digests matched. Nothing in this tree is repaired in place: fixes go to `derived/`, so the
digests keep verifying.

Row counts below are physical lines. "Valid" is what the strict reader in `webmix/io.py`
accepts; the difference is the defect described in the last section, not a difference of opinion
about the schema.

## Files

| File | Rows | Valid | Human | Synthetic | Role |
|---|---|---|---|---|---|
| `benchmark/webmix_collapse_v5_master.jsonl` | 10,668 | 10,644 | 5,274 | 5,370 | full corpus, generations 1 to 5 |
| `benchmark/webmix_collapse_v5_train.jsonl` | 9,512 | 9,488 | 5,274 | 4,214 | in-domain pool, generation 1 only |
| `controlled_splits/webmix_collapse_clean.jsonl` | 500 | 498 | 498 | 0 | 0% contamination |
| `controlled_splits/webmix_collapse_5pct.jsonl` | 500 | 496 | 471 | 25 | 5% contamination |
| `controlled_splits/webmix_collapse_10pct.jsonl` | 500 | 500 | 450 | 50 | 10% contamination |
| `controlled_splits/webmix_collapse_20pct.jsonl` | 500 | 499 | 399 | 100 | 20% contamination |
| `controlled_splits/webmix_collapse_40pct.jsonl` | 500 | 499 | 299 | 200 | 40% contamination |
| `controlled_splits/webmix_collapse_60pct.jsonl` | 500 | 498 | 198 | 300 | 60% contamination |
| `ood_v2/ood_large_benchmark.jsonl` | 1,478 | 1,469 | 791 | 678 | the OOD set used by the paper's detector sweep |
| `ood_v2/ood_eval_qwen3b.jsonl` | 1,600 | 1,591 | 791 | 800 | Qwen2.5-3B rewrites plus the human halves |
| `ood_v2/ood_eval_llama8b.jsonl` | 1,599 | 1,590 | 791 | 799 | Llama-3.1-8B rewrites plus the human halves |
| `ood_v2/ood_eval_gpt4o.jsonl` | 1,600 | 1,591 | 791 | 800 | GPT-4o rewrites plus the human halves |
| `ood_v2/ood_eval_gpt4o_mini.jsonl` | 1,600 | 1,591 | 791 | 800 | GPT-4o-mini rewrites plus the human halves |
| `ood_v2/ood_multigen_qwen3b.jsonl` | 800 | 0 | 0 | 800 | duplicate view of the synthetic half above, no `id` |
| `ood_v2/ood_multigen_llama8b.jsonl` | 799 | 0 | 0 | 799 | duplicate view of the synthetic half above, no `id` |
| `ood_v2/ood_multigen_gpt4o.jsonl` | 800 | 800 | 0 | 800 | synthetic-only view, has `id` |
| `ood_v2/ood_multigen_gpt4o_mini.jsonl` | 800 | 800 | 0 | 800 | synthetic-only view, has `id` |
| `original_generation/original_gen_human.jsonl` | 400 | 397 | 397 | 0 | human half of the length-inversion set |
| `original_generation/original_gen_synthetic.jsonl` | 387 | 387 | 0 | 387 | from-scratch generations, no seed document |
| `seed/seed_corpus.jsonl` | 2,000 | 1,992 | 1,992 | 0 | C4 seed documents the rewrites were produced from |
| `lineage/ood_lineage.jsonl` | 1,600 | 1,600 | 0 | 1,600 | derived parent links for the two GPT-4o subsets |

`lineage/ood_lineage.jsonl` is the one file here that is not raw release data. It restates the
GPT-4o and GPT-4o-mini synthetic rows with a `parent_id`, reconstructed from the generator's
positional enumeration and cross-checked against the persisted human ordering, the domain and
the original word count. It carries no new text and no new labels. It is a consistency-checked
reconstruction, not a copy of the original request logs.

## Which file to use

* In-domain detection, the 9,462-document set the paper reports: the intersection of the five
  feature caches in `historical/experiments/results/`, all of whose IDs come from
  `benchmark/webmix_collapse_v5_train.jsonl`. Three caches cover all 9,512 training rows; the
  burstiness cache is missing 16 and the syntactic cache 35, one of which overlaps, so the
  intersection is 9,462.
* OOD detection: `ood_v2/ood_large_benchmark.jsonl`, the set the paper's detector sweep uses:
  678 synthetic documents from three small models served locally (Qwen2.5-3B, Gemma2-2B and
  Llama-3.2-3B), plus 791 valid human documents. The domains are held out; the generators are not,
  since the same three models contribute 103 of the 4,214 in-domain synthetic documents.
* Per-generator OOD work: the four `ood_eval_*` files. Prefer these over the `ood_multigen_*`
  files, which are redundant synthetic-only views and two of which lack IDs.
* The length-inversion check: both `original_generation/` files together, 787 documents. Three of
  the human rows carry the mojibake defect described below, which is why the strict reader counts
  397 of 400. `tools/combine_original_generation.py` joins the two files into
  `derived/original_generation/original_gen_combined.jsonl` with the released text unchanged,
  and the zero-shot runs on this split score all 787.

## Contamination splits are not disjoint

The six split files hold 3,000 rows covering 2,048 distinct documents. 773 documents appear in
more than one split (688 human, 85 synthetic), and pairwise overlap runs from 46 documents (5%
with 60%) to 120 (5% with clean). Each split is internally duplicate-free and its stated
contamination rate is exact, so a split is a valid sample at its own rate. What does not hold is
treating two splits as independent or disjoint evaluation sets.

The splits also carry documents that appear nowhere else. Of the 588 distinct synthetic
documents they draw on, 376 are generation-1 rewrites also present in the training pool, and 212
are generation-2 to generation-5 rewrites (56, 53, 50 and 53 respectively) that appear in
neither `master` nor `train`. Anyone rebuilding a train/test division from this release should
group by seed document across every file rather than assume the pool and the splits are separate
populations. `python -m webmix folds` does this: it builds connected components over exact
normalized text and observed or inferred lineage, then partitions components rather than rows.

## Exact-duplicate human documents

679 pairs of byte-identical human documents sit inside the 9,462-document in-domain set, each
published under two IDs, typically `c4_NNNNNN` alongside `c4_MMMMMM_human`. No pair mixes
labels and no group is larger than two rows. This matters because the grouping rule used by the
original classifier derives a group from the ID, so the two copies of one text end up in
different groups and 523 of the 679 pairs land on opposite sides of a 5-fold GroupKFold
boundary. `audit/scripts/duplicate_text_leakage.py` measures the effect on AUROC. The
grouping in `webmix/grouping.py` merges identical text into one component, so evaluations run
through the CLI are not exposed to it.

## The 1,713 validation issues

`python -m webmix audit` reports 1,713 issues across 16 files. They are two defects.

**1,599 rows with no `id` field**, all in `ood_multigen_llama8b.jsonl` (799) and
`ood_multigen_qwen3b.jsonl` (800). Every row in those two files is affected, which is why their
valid count is zero. They carry `original_id`, `domain`, `source_model`, `word_count`, `label`
and `is_synthetic`, but with no `id` they cannot be joined to anything. Recover them with:

```
python tools/repair_missing_ids.py
```

That writes `derived/ood_v2_ids/` and a report. The rule is an exact text match against the
canonical `ood_eval_*` file, with four checks: exactly one match, the recovered ID extends the
row's own `original_id`, domain and label agree, and the recovered IDs are unique. If any row
fails, nothing is written.

**114 rows whose text contains cp1252 mojibake control characters**, spread across the other 14
files: U+0085 and characters in the 0x80 to 0x9F range, the usual signature of Windows-1252
bytes decoded as Latin-1. The largest concentrations are 24 rows each in `master` and `train`
and 9 rows in each of the five `ood_v2/ood_*eval*` and benchmark files, which are the same
underlying IMDb documents seen through different views. The released rows are left as they are,
because the digests in `croissant.json` have to keep verifying and because the OOD lineage
reconstruction depends on the positional enumeration of the human rows, so dropping or reordering
a row would silently mislabel parents. `results/audit.json` lists the file and line number of
every one of them. Repair them into copies under `derived/` with:

```
python tools/repair_mojibake_text.py
```

The rule reverses the mis-decode rather than guessing at intent: a run of non-ASCII characters
that contains a forbidden character is encoded back to bytes and decoded as UTF-8 when that
yields a shorter, control-free string, and otherwise each forbidden byte in 0x80 to 0x9F is
replaced by the character cp1252 assigns to it. 459 characters are substituted and 13 U+0003
removed. The tool refuses to write if any other forbidden code point turns up, if any field other
than `text` changes, or if the repair changes which documents share identical text, since that
last property is what fixes the components and therefore the folds. `reproduce.sh` runs it before
the fold and evaluation steps and points them at the repaired copies.

## License

The WebMix-Collapse annotations, splits and metadata are released under CC BY 4.0. The human
text comes from C4, IMDb, AG News, DBpedia and Amazon Reviews, and the terms of those sources
continue to apply; this release asserts no new rights over that text and no independent rights
verification has been performed.
