# Results added during the ICLR 2027 discussion

| File | Paper location | Script |
|---|---|---|
| fastdetectgpt_gpt2_indomain.jsonl, binoculars_gpt2_indomain.jsonl (+ _summary.json) | Appendix AC | experiments/scripts/e1_cap.py, e1_withinclass.py |
| truncation_results.json | Appendix AB, Section 5.2 | experiments/scripts/truncation_intervention.py |
| scale_heldout.json | Table 16, Section 5.4 | experiments/scripts/scale_heldout.py |

The zero-shot score files hold one line per in-domain document (id, score, label, word_count, orientation).
`indomain_bench.jsonl` named in the summaries is the 9,462-document in-domain set (id, text, label) built from the released train file.
