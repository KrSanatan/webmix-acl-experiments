#!/usr/bin/env python3
import os
import json
import re
import math
from collections import Counter
import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from scipy.stats import skew, kurtosis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")

RESULTS = "experiments/results"
OUT = "runs/r1_corrected_ci.json"
MASTER = "data/benchmark/webmix_collapse_v5_master.jsonl"
BOOTSTRAP_SEED = 54321
N_BOOTSTRAP = 1000

S1 = ["ppl_mean", "ppl_variance", "ppl_skewness", "ppl_kurtosis"]
S2 = ["lex_ttr", "lex_hapax_ratio", "lex_yules_k", "lex_bigram_entropy"]
S3 = ["burst_mean_burstiness", "burst_vocab_concentration", "burst_topic_coherence"]
S4 = ["syn_depth_mean", "syn_depth_var", "syn_dep_dist_mean", "syn_sent_len_var"]
S5 = ["sim_compression_ratio", "sim_trigram_repetition", "sim_para_sim_mean", "sim_para_sim_max"]
ALL_FEATURES = S1 + S2 + S3 + S4 + S5

_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
_model = GPT2LMHeadModel.from_pretrained("gpt2").eval()


def strip_think(text):
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    if "<think>" in text:
        return text.split("<think>")[0].strip()
    return text


def perplexity_features(text):
    inputs = _tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    ids = inputs["input_ids"]
    if ids.shape[1] < 10:
        return None
    with torch.no_grad():
        outputs = _model(ids, labels=ids)
        shifted_logits = outputs.logits[..., :-1, :].contiguous()
        shifted_labels = ids[..., 1:].contiguous()
        token_losses = torch.nn.CrossEntropyLoss(reduction="none")(
            shifted_logits.view(-1, shifted_logits.size(-1)),
            shifted_labels.view(-1),
        ).numpy()
    return {
        "ppl_mean": float(token_losses.mean()),
        "ppl_variance": float(token_losses.var()),
        "ppl_skewness": float(skew(token_losses)),
        "ppl_kurtosis": float(kurtosis(token_losses)),
    }


def lexical_features(text):
    words = text.lower().split()
    if len(words) < 20:
        return None
    total = len(words)
    word_counts = Counter(words)
    ttr = len(word_counts) / total
    hapax_ratio = sum(1 for c in word_counts.values() if c == 1) / total
    freq_of_freq = Counter(word_counts.values())
    sum_term = sum((freq ** 2) * count for freq, count in freq_of_freq.items())
    yules_k = 10000 * (sum_term - total) / (total ** 2)
    bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
    bigram_counts = Counter(bigrams)
    total_bigrams = len(bigrams)
    entropy = 0.0
    for count in bigram_counts.values():
        p = count / total_bigrams
        entropy -= p * math.log2(p)
    return {
        "lex_ttr": ttr,
        "lex_hapax_ratio": hapax_ratio,
        "lex_yules_k": yules_k,
        "lex_bigram_entropy": entropy,
    }


def load_signal(filename):
    docs = {}
    for line in open(os.path.join(RESULTS, filename)):
        record = json.loads(line)
        docs[record["id"]] = record
    return docs


def c4_number(doc_id):
    match = re.search(r"c4_(\d+)", doc_id)
    return match.group(1) if match else None


def feature_value(row, key):
    value = row.get(key, 0.0)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    return float(value)


def is_r1(model):
    return "R1" in str(model) or "DeepSeek" in str(model)


def is_small(model):
    return model == "human" or any(
        tag in model.lower() for tag in ["1b", "1.5b", "2b", "3b", "3.8b", "mini"]
    )


def is_frontier(model):
    return model == "human" or any(
        tag in model.lower() for tag in ["8b", "17b", "70b", "671b", "deepseek", "maverick"]
    )


signals = {
    name: load_signal(filename)
    for name, filename in [
        ("s1", "signal1_perplexity.jsonl"),
        ("s2", "signal2_lexical.jsonl"),
        ("s3", "signal3_burstiness.jsonl"),
        ("s4", "signal4_syntactic.jsonl"),
        ("s5", "signal5_similarity.jsonl"),
    ]
}
common = set(signals["s1"])
for name in ["s2", "s3", "s4", "s5"]:
    common &= set(signals[name])
common = sorted(common)

master_r1 = {}
for line in open(MASTER):
    doc = json.loads(line)
    if is_r1(doc.get("model", "")):
        master_r1[c4_number(doc["id"])] = doc["text"]

r1_ids = [doc_id for doc_id in common if is_r1(signals["s1"][doc_id].get("model", ""))]


def build_r1_rows(strip):
    rows = {}
    for doc_id in r1_ids:
        text = master_r1.get(c4_number(doc_id))
        if text is None:
            continue
        text = strip_think(text) if strip else text
        ppl = perplexity_features(text)
        lexical = lexical_features(text)
        if ppl is None or lexical is None:
            continue
        row = dict(signals["s1"][doc_id])
        row.update(ppl)
        row.update(lexical)
        for key in S3:
            row[key] = signals["s3"][doc_id].get(key, 0.0)
        for key in S4:
            row[key] = signals["s4"][doc_id].get(key, 0.0)
        for key in S5:
            row[key] = signals["s5"][doc_id].get(key, 0.0)
        rows[doc_id] = row
    return rows


def base_row(doc_id):
    features = {}
    for name, cols in [("s1", S1), ("s2", S2), ("s3", S3), ("s4", S4), ("s5", S5)]:
        for key in cols:
            features[key] = feature_value(signals[name][doc_id], key)
    base = signals["s1"][doc_id]
    return {
        "id": doc_id,
        "is_synthetic": int(base["is_synthetic"]),
        "model": base.get("model", "human"),
        **features,
    }


def run(strip):
    r1_rows = build_r1_rows(strip)
    records = []
    for doc_id in common:
        if doc_id in r1_rows:
            row = r1_rows[doc_id]
            features = {key: feature_value(row, key) for key in ALL_FEATURES}
            base = signals["s1"][doc_id]
            records.append({
                "id": doc_id,
                "is_synthetic": int(base["is_synthetic"]),
                "model": base.get("model", "human"),
                **features,
            })
        else:
            records.append(base_row(doc_id))

    frame = pd.DataFrame(records)
    frame["is_small"] = frame["model"].apply(is_small)
    frame["is_frontier"] = frame["model"].apply(is_frontier)

    train = frame[frame.is_small].copy()
    frontier_synth = frame[(frame.is_frontier) & (frame.is_synthetic == 1)].copy()
    human = frame[frame.is_synthetic == 0].sample(
        n=min(len(frontier_synth), (frame.is_synthetic == 0).sum()),
        random_state=42,
    )
    test = pd.concat([human, frontier_synth])

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train[ALL_FEATURES].values)
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
        n_jobs=1,
    )
    clf.fit(train_features, train["is_synthetic"].values)

    test_mask = test["model"].str.contains("R1|DeepSeek", case=False, regex=True) | (test.is_synthetic == 0)
    test_subset = test[test_mask].copy()
    probabilities = clf.predict_proba(scaler.transform(test_subset[ALL_FEATURES].values))[:, 1]
    labels = test_subset["is_synthetic"].values
    auroc = roc_auc_score(labels, probabilities)

    rng = np.random.RandomState(BOOTSTRAP_SEED)
    n = len(labels)
    bootstrap_aurocs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.randint(0, n, n)
        if len(set(labels[idx])) < 2:
            continue
        bootstrap_aurocs.append(roc_auc_score(labels[idx], probabilities[idx]))
    ci = [float(np.percentile(bootstrap_aurocs, 2.5)), float(np.percentile(bootstrap_aurocs, 97.5))]

    return {
        "strip": strip,
        "n_r1_test": int((labels == 1).sum()),
        "n_human_test": int((labels == 0).sum()),
        "r1_vs_human_auroc": float(auroc),
        "ci95": ci,
    }


def main():
    raw = run(False)
    stripped = run(True)
    result = {"raw": raw, "stripped": stripped}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(result, open(OUT, "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
