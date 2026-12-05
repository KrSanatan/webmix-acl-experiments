# WebMix-Collapse — experiments for the ACL 2027 version

**Private repository. Keep it private while the paper is under double-blind review** (ICLR 2027 decision
16 Dec 2026; ACL 2027 / ARR deadline 4 Jan 2027).

This repository contains everything needed to run the new experiments on another machine:
- **The data and released code** of the paper (`supplementary/`, the submitted supplementary material plus
  the rebuttal scripts and scores).
- **The new experiment scripts** (`acl/`).
- **A pinned environment** (`environment/`).
- **One command that runs everything** (`run_all.sh`).

Every script first checks that it reproduces the paper's headline numbers (word count AUROC 0.942,
SynDet-Lite 0.987). If that check fails, it stops instead of producing numbers that cannot be compared.

## Quick start (on the other machine)

**1. Clone and set up the environment.**

```bash
git clone https://github.com/KrSanatan/webmix-acl-experiments.git
```

```bash
cd webmix-acl-experiments
```

```bash
bash environment/setup.sh
```

```bash
source .venv/bin/activate
```

The setup script uses conda if it is installed, otherwise `python3.11 -m venv`. If you use conda, activate
with `conda activate ./.venv` instead of the `source` line.

**2. Optional: a smoke test of every step (about 30–60 minutes on CPU).**

```bash
QUICK=1 bash run_all.sh
```

**3. The full run.** On a machine with an NVIDIA GPU:

```bash
DEVICE=cuda bash run_all.sh
```

On a CPU-only machine:

```bash
bash run_all.sh
```

**4. Bring the results back.** Copy the `results/` folder back, or commit and push it to a new branch:

```bash
git checkout -b results-$(hostname)
```

```bash
git add results && git commit -m "results from $(hostname)"
```

```bash
git push -u origin HEAD
```

All steps are **resumable**: if the machine stops, run the same command again and finished work is skipped.

### Exp 2 needs a language model

Option A, local and free: install [Ollama](https://ollama.com), start it with `ollama serve`, then pull the
paper's small models:

```bash
ollama pull llama3.2:3b && ollama pull qwen2.5:3b && ollama pull gemma2:2b && ollama pull phi3:mini
```

Option B, an API: put the key in an environment variable, never in a file in this repository:

```bash
export OPENAI_API_KEY=...
```

```bash
python acl/exp2_prompt_sweep.py --backend openai --models gpt-4o-mini --per-bin 30 --short 30
```

To skip Exp 2 entirely: `SKIP_LLM=1 bash run_all.sh`.

## What each experiment answers

| Step | Script | Question | Cost |
|---|---|---|---|
| Exp 0 | `acl/exp0_pipeline_audit.py` | How were the rewrites produced? Checks input truncation (the generation scripts sent only the first 1,500 characters), recovers each rewrite's true source, and tests whether the folds leak | CPU, ~1 min |
| Exp 3 | `acl/exp3_length_attribution.py` | How much of each detector's AUROC is length? Exact decomposition into same-length and cross-length pairs, length-adjusted AUROC, and calibration vs shortcut | CPU, ~1 min |
| Theory | `acl/theory_transport.py` | Can the reversed-split AUROC be predicted from in-domain data alone, assuming only length changes? Gives bounds and a model-based prediction | CPU, ~2 min |
| Theory | `acl/theory_attractor.py` | Does rewriting pull length toward a fixed point? Fits `L_out = c·L_in^β` and predicts rewrite depths 2–5 | CPU, seconds |
| Exp 5 | `acl/exp5_prevalence_bias.py` | Does length bias corpus-level estimates of the share of AI text? Compares classify-and-count, adjusted count, mixture MLE and a length-stratified correction on the 0–60% contamination splits | CPU, ~1 min |
| Exp 4 | `acl/exp4_more_detectors.py` | Do other detectors pass or fail CAP? RADAR (trained) and GPT-2 likelihood / log-rank / LRR on the in-domain, out-of-domain and reversed sets | CPU 2–3 h, GPU minutes |
| Exp 1 | `acl/exp1_formatting_vs_length.py` | Is it length or formatting? Surface cues, then counterfactual reformatting (strip blank lines from rewrites, add them to human text, swap both) re-scored with SynDet-Lite, Fast-DetectGPT and Binoculars | CPU 15–18 h, GPU 1–2 h |
| Exp 2 | `acl/exp2_prompt_sweep.py` | Does the length gap survive other prompts, and how much of it comes from input truncation? Original prompt with truncated vs full input, an explicit length target, structure-preserving and minimal prompts | Ollama: hours; API: about $1–3 |

## Hardware

| Machine | Effect |
|---|---|
| NVIDIA GPU | Exp 1 and Exp 4 run in 1–2 hours instead of about a day. Use `DEVICE=cuda`. |
| CPU only | Everything works at GPT-2 scale, as in the paper; the long steps take an overnight run. |
| Apple Silicon | `DEVICE=mps` may speed up the language-model steps; CPU is the tested path. |
| Disk / network | About 3 GB of model downloads (GPT-2, GPT-2-medium, MiniLM, RADAR), plus Ollama models if used. |

## Layout

```
acl/              new experiment scripts (common.py holds paths, loaders, AUROC, bootstrap, CAP matching)
environment/      requirements.txt (pinned) and setup.sh
supplementary/    the paper's released data, code and per-document scores (unchanged)
results/          output of every experiment (JSON); results_mac_reference/ holds the runs made on the
                  author's Mac for comparison
work/             intermediate files (re-created automatically; not committed)
run_all.sh        runs everything in order
```

## Notes

- **RADAR licence.** RADAR (`TrustSafeAI/RADAR-Vicuna-7B`) is licensed for non-commercial use only.
  Exp 4 assumes that index 0 of its output is the AI-text probability, following RADAR's official demo, and
  prints the in-domain AUROC so the convention can be checked.
- **Secrets.** Nothing in this repository needs a secret, except Exp 2 with an API backend. That reads its key
  from the `OPENAI_API_KEY` environment variable.
- **Matching the paper.** The numerics are pinned to the versions the paper used (numpy 1.26.4, xgboost 2.1.4,
  scikit-learn 1.5.2, torch 2.5.1, transformers 4.46.3). Language-model scores can differ in the last digits
  between CPU and GPU.
