# Offline run, 6 Dec 2026 — what the three experiments found

Run on the author's Mac (CPU, offline), started 10:00 and finished 23:05. All three steps completed. Raw numbers are in
`exp2_prompt_sweep.json`, `exp4_more_detectors.json`, `exp1_formatting_vs_length.json` and the log is in
`offline_run_log.txt`.

**Checks done before trusting the numbers**
- Exp 4 and Exp 1 passed the reproduction gate: word count 0.942 and SynDet-Lite 0.987 in-domain. Exp 2 generates
  new text and does not use the benchmark data, so it has no gate.
- Exp 4: the reversed-split and out-of-domain numbers are identical to the earlier 300-document reference run.
- Exp 2: Ollama read the whole prompt in the full-input condition. For the longest source (998 words), it reported 1,172
  prompt tokens, with a 4,096-token context. So "full input" really was full.
- Exp 1: every re-extracted feature is finite, with no NaN or inf. A numpy overflow warning in the log came from an
  intermediate step and did not reach any feature.

## Exp 2. Is the length gap made by the pipeline? Mostly, but not entirely.

Same prompt as the release, two local 3B models, 120 C4 sources (200–1,000 words) plus 30 short ones.

| | Input cut to 1,500 characters (as released) | Whole document |
|---|---|---|
| Rewrite length | flat at about 190 words, whatever the source length | grows with the source |
| Word count AUROC, source vs rewrite | 0.98 (both models) | 0.84 (Llama 3.2), 0.79 (Qwen 2.5) |

- **The truncation explains most of the gap.** Cutting the input is the main reason rewrites look short. The drop in
  word count AUROC is 0.14 (Llama 3.2) and 0.19 (Qwen 2.5). Their 95% bootstrap intervals are 0.11–0.17 and 0.16–0.22.
- **The models still compress long documents.** With the whole document, 650–1,000-word sources still come back
  about 2.2–2.4 times shorter. So a smaller, real length gap remains.
- **The 600-token output cap never bound.** The longest output under the cap was 265 words.
- **Caveat:** these are two small local models with a single sample each, not the benchmark's generators.

## Exp 4. Other detectors through the length check (full in-domain set)

- **RADAR (trained) fails the reversed split and recovers when lengths are matched.** It scores 0.92 in-domain and
  0.73 on the reversed split, and 0.96 after length matching. In-domain, its score is strongly tied to length
  (ρ = −0.61). Use 0.92 from now on: the 300-document sample gave 0.93.
- **The GPT-2 statistics pass.** Log-likelihood, log-rank and LRR score 0.98–0.99 on the reversed split, and stay at
  0.96–0.97 when matched. They are weak in-domain, at 0.59–0.66.

## Exp 1. Length or formatting? Both, and they are separate shortcuts.

- **Blank lines are a second artifact, as strong as length.** No human document in the benchmark has a blank line,
  and 3,967 rewrites do. The blank-line flag alone scores 0.976.
- **Swapping the formatting barely moves the overall SynDet-Lite AUROC (0.985 → 0.966), because length still
  carries it.** In the swap, blank lines are removed from the rewrites and added to the human texts.
- **Among length-matched pairs, SynDet-Lite drops from 0.90 to 0.76** (0.83 if retrained). So part of its
  "within-length" signal was formatting. A real signal remains above chance.
- **The zero-shot detectors do not use formatting.** Fast-DetectGPT and Binoculars hardly change. Fast-DetectGPT
  even improves slightly when blank lines are removed from the rewrites.
- **Word count does not change.** It stays at 0.94 in all conditions, as expected.

## Fix made after the run

`acl/exp1_formatting_vs_length.py` wrote its results but then hung at Python shutdown. This is the known macOS clash
of two OpenMP runtimes (torch and xgboost). It now exits directly after writing, so later runs do not stall.
