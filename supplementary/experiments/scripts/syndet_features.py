#!/usr/bin/env python3
"""The nineteen SynDet-Lite features, in one implementation.

Why this file exists. The released package contains three separate implementations of these
nineteen features, under the same nineteen names:

  1. historical/source/src/detection/signal{1..5}_*.py, which produced the released in-domain
     feature caches and therefore the features SynDet-Lite was trained on;
  2. historical/source/src/detection/eval_ood_v2.py, which produced the shipped out-of-domain
     predictions and the out-of-domain AUROC the paper reported;
  3. historical/source/src/detection/extract_ood_features_v2.py, a self-contained extractor whose
     output file is not in the release.

They do not agree. The differences are not rounding. Signal 1 in (2) exponentiates the per-token
negative log probability while (1) and (3) leave it in nats, so its four features are on a different
scale entirely. All three compute the three burstiness features from different quantities:
(1) from the inter-arrival gaps of topic words, the variance of topic-word density across four
windows and a five-word co-occurrence rate; (2) from the variance of word frequencies, the
type-token ratio and the standard deviation of top-twenty density in sliding windows; (3) from
per-sentence presence indicators, the mass of the top fifth of the vocabulary and the Jaccard
overlap of consecutive sentences. Smaller disagreements run through signals 2, 4 and 5.

A model trained on features from (1) and evaluated on features from (2) is not being measured under
domain shift. It is being handed a different feature space. This module is a port of (1), the
implementation behind the training caches, so that both sides of a transfer comparison are computed
the same way. verify_syndet_features.py checks the port against the released caches before anything
downstream is allowed to use it.

Ported verbatim in substance from signal1_perplexity.py, signal2_lexical.py, signal3_burstiness.py,
signal4_syntactic.py and signal5_similarity.py: the same thresholds, the same minimum-length skips,
the same truncation limits, the same formulas, the same models (GPT-2 117M, spaCy en_core_web_sm
with the NER component disabled, all-MiniLM-L6-v2). Only the surrounding I/O differs. Where the
original returned None the port returns None, because whether a document is scored at all is part of
the measurement.

Needs torch, transformers, spacy with en_core_web_sm, and sentence-transformers. Models load lazily,
so importing this module to reach the pure-Python signals costs nothing.
"""

import gzip
import math
from collections import Counter

import numpy as np

S1_FEATURES = ["ppl_mean", "ppl_variance", "ppl_skewness", "ppl_kurtosis"]
S2_FEATURES = ["lex_ttr", "lex_hapax_ratio", "lex_yules_k", "lex_bigram_entropy"]
S3_FEATURES = ["burst_mean_burstiness", "burst_vocab_concentration", "burst_topic_coherence"]
S4_FEATURES = ["syn_depth_mean", "syn_depth_var", "syn_dep_dist_mean", "syn_sent_len_var"]
S5_FEATURES = ["sim_compression_ratio", "sim_trigram_repetition", "sim_para_sim_mean",
               "sim_para_sim_max"]
ALL_FEATURES = S1_FEATURES + S2_FEATURES + S3_FEATURES + S4_FEATURES + S5_FEATURES

GPT2_NAME = "gpt2"
SPACY_NAME = "en_core_web_sm"
EMBEDDER_NAME = "all-MiniLM-L6-v2"

_gpt2 = None
_spacy = None
_embedder = None


# ---- the three statistics the originals compute by hand ---------------------------------------
# scipy's skew and kurtosis divide by the sample standard deviation; these divide by the population
# one, as the originals do. Keeping the original form matters because the caches were written with
# it.

def _skewness(x):
    mean = np.mean(x)
    std = np.std(x)
    if std == 0:
        return 0.0
    return float(np.mean(((x - mean) / std) ** 3))


def _kurtosis(x):
    mean = np.mean(x)
    std = np.std(x)
    if std == 0:
        return 0.0
    return float(np.mean(((x - mean) / std) ** 4) - 3)


def _tree_depth(token):
    """Depth of the subtree below a token, as signal4_syntactic.py computes it."""
    children = list(token.children)
    if not children:
        return 0
    return 1 + max(_tree_depth(child) for child in children)


# ---- lazily loaded models ---------------------------------------------------------------------

def gpt2():
    global _gpt2
    if _gpt2 is None:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        tokenizer = GPT2TokenizerFast.from_pretrained(GPT2_NAME)
        model = GPT2LMHeadModel.from_pretrained(GPT2_NAME)
        model.eval()
        # The originals ran on Apple MPS where available and CPU otherwise. This host has neither an
        # MPS device nor a CUDA one for this environment, so CPU it is; float32 either way.
        device = torch.device("cpu")
        model = model.to(device)
        _gpt2 = (tokenizer, model, device)
    return _gpt2


def spacy_pipeline():
    global _spacy
    if _spacy is None:
        import spacy
        nlp = spacy.load(SPACY_NAME)
        nlp.disable_pipes(["ner"])
        _spacy = nlp
    return _spacy


def embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDER_NAME)
    return _embedder


# ---- S1, perplexity profile -------------------------------------------------------------------

def _summarize(values):
    return {
        "ppl_mean": float(np.mean(values)),
        "ppl_variance": float(np.var(values)),
        "ppl_skewness": _skewness(values),
        "ppl_kurtosis": _kurtosis(values),
    }


def signal1_variants(text):
    """The same GPT-2 pass summarized under both conventions found in the release.

    "nats" summarizes the per-token loss straight out of CrossEntropyLoss(reduction="none"), the
    negative log probability in nats. This is what signal1_perplexity.py wrote into the caches
    SynDet-Lite was trained on, and what `signal1` returns.

    "exponentiated" summarizes exp of that same per-token loss, which is what eval_ood_v2.py
    computed for the out-of-domain documents. Both are returned from one forward pass so that the
    effect of the convention can be measured on identical rows rather than argued about.
    """
    import torch
    tokenizer, model, device = gpt2()
    try:
        inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True).to(device)
        input_ids = inputs["input_ids"]
        if input_ids.shape[1] < 10:
            return None
        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
            token_loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )
        values = token_loss.cpu().numpy()
        return {"nats": _summarize(values), "exponentiated": _summarize(np.exp(values))}
    except Exception:
        return None


def signal1(text):
    """Four statistics of the per-token cross-entropy under GPT-2, in nats."""
    both = signal1_variants(text)
    return None if both is None else both["nats"]


# ---- S2, lexical diversity --------------------------------------------------------------------

def signal2(text):
    """Type-token ratio, hapax ratio, Yule's K and bigram entropy over whitespace tokens."""
    try:
        words = text.lower().split()
        if len(words) < 20:
            return None
        total_words = len(words)
        word_counts = Counter(words)
        n_unique = len(word_counts)

        hapax = sum(1 for count in word_counts.values() if count == 1)

        freq_of_freq = Counter(word_counts.values())
        sum_term = sum((freq ** 2) * count for freq, count in freq_of_freq.items())
        yules_k = 10000 * (sum_term - total_words) / (total_words ** 2)

        bigrams = [(words[i], words[i + 1]) for i in range(len(words) - 1)]
        bigram_counts = Counter(bigrams)
        total_bigrams = len(bigrams)
        bigram_entropy = 0.0
        if total_bigrams > 0:
            for count in bigram_counts.values():
                p = count / total_bigrams
                if p > 0:
                    bigram_entropy -= p * math.log2(p)

        return {
            "lex_ttr": n_unique / total_words,
            "lex_hapax_ratio": hapax / total_words,
            "lex_yules_k": yules_k,
            "lex_bigram_entropy": bigram_entropy,
        }
    except Exception:
        return None


# ---- S3, burstiness ---------------------------------------------------------------------------

def signal3(text):
    """Inter-arrival burstiness, topic-word density variance over four windows, co-occurrence rate.

    Topic words are those appearing 2 to 10 times with more than three characters. A document with
    fewer than three of them is not scored, which is why the released cache holds 9,496 rows rather
    than 9,512.
    """
    try:
        words = text.lower().split()
        if len(words) < 30:
            return None
        word_counts = Counter(words)
        topic_words = {w for w, c in word_counts.items() if 2 <= c <= 10 and len(w) > 3}
        if len(topic_words) < 3:
            return None

        burst_scores = []
        for word in topic_words:
            positions = [i for i, w in enumerate(words) if w == word]
            if len(positions) < 2:
                continue
            gaps = np.diff(positions).astype(float)
            mean_gap = np.mean(gaps)
            std_gap = np.std(gaps)
            if mean_gap + std_gap > 0:
                burst_scores.append((std_gap - mean_gap) / (std_gap + mean_gap))
        mean_burstiness = float(np.mean(burst_scores)) if burst_scores else 0.0

        window_size = max(len(words) // 4, 10)
        windows = [
            words[i:i + window_size]
            for i in range(0, len(words), window_size)
            if len(words[i:i + window_size]) >= 5
        ]
        window_densities = [
            sum(1 for w in window if w in topic_words) / len(window) for window in windows
        ]
        vocab_concentration = float(np.var(window_densities)) if window_densities else 0.0

        cooccurrence_count = 0
        total_pairs = 0
        for i, word in enumerate(words):
            if word in topic_words:
                neighbors = words[max(0, i - 5):i] + words[i + 1:min(len(words), i + 6)]
                cooccurrence_count += sum(1 for w in neighbors if w in topic_words)
                total_pairs += len(neighbors)
        topic_coherence = cooccurrence_count / total_pairs if total_pairs > 0 else 0.0

        return {
            "burst_mean_burstiness": mean_burstiness,
            "burst_vocab_concentration": vocab_concentration,
            "burst_topic_coherence": topic_coherence,
        }
    except Exception:
        return None


# ---- S4, syntactic depth ----------------------------------------------------------------------

def signal4(text):
    """Subtree depth mean and variance, mean dependency distance, sentence-length variance.

    Only the first 2,000 characters are parsed, and a document with fewer than three sentences in
    that window is not scored.
    """
    try:
        nlp = spacy_pipeline()
        doc = nlp(text[:2000])
        sentences = list(doc.sents)
        if len(sentences) < 3:
            return None

        depths = []
        for sent in sentences:
            roots = [t for t in sent if t.dep_ == "ROOT"]
            if roots:
                depths.append(_tree_depth(roots[0]))
        if len(depths) < 2:
            return None

        dep_distances = [abs(t.i - t.head.i) for t in doc if t.dep_ != "ROOT"]
        sent_lengths = [len(list(sent)) for sent in sentences]

        return {
            "syn_depth_mean": float(np.mean(depths)),
            "syn_depth_var": float(np.var(depths)),
            "syn_dep_dist_mean": float(np.mean(dep_distances)) if dep_distances else 0.0,
            "syn_sent_len_var": float(np.var(sent_lengths)),
        }
    except Exception:
        return None


# ---- S5, self-similarity ----------------------------------------------------------------------

def signal5(text):
    """gzip ratio, repeated-trigram type fraction, and paragraph embedding similarity.

    Paragraphs are the newline-separated blocks longer than 30 characters; a document with fewer
    than two of them falls back to its first six sentences split on full stops, and one with fewer
    than two of those gets zeros rather than a skip.
    """
    try:
        words = text.split()
        if len(words) < 30:
            return None

        text_bytes = text.encode("utf-8")
        compressed = gzip.compress(text_bytes, compresslevel=9)
        compression_ratio = len(compressed) / len(text_bytes)

        trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
        trigram_counts = Counter(trigrams)
        repeated = sum(1 for c in trigram_counts.values() if c > 1)
        trigram_repetition = repeated / len(trigrams) if trigrams else 0.0

        paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 30]
        if len(paragraphs) < 2:
            sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
            paragraphs = sentences[:6]

        if len(paragraphs) < 2:
            para_sim_mean = 0.0
            para_sim_max = 0.0
        else:
            paragraphs = paragraphs[:8]
            embeddings = embedder().encode(paragraphs, show_progress_bar=False)
            similarities = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    a, b = embeddings[i], embeddings[j]
                    denom = np.linalg.norm(a) * np.linalg.norm(b)
                    if denom > 0:
                        similarities.append(float(np.dot(a, b) / denom))
            para_sim_mean = float(np.mean(similarities)) if similarities else 0.0
            para_sim_max = float(np.max(similarities)) if similarities else 0.0

        return {
            "sim_compression_ratio": compression_ratio,
            "sim_trigram_repetition": trigram_repetition,
            "sim_para_sim_mean": para_sim_mean,
            "sim_para_sim_max": para_sim_max,
        }
    except Exception:
        return None


SIGNALS = {"s1": signal1, "s2": signal2, "s3": signal3, "s4": signal4, "s5": signal5}


def extract(text, families=("s1", "s2", "s3", "s4", "s5")):
    """All nineteen features, or None if any requested family declines to score the document.

    Declining matters: the caches were built family by family, and a document missing from any one
    of them never reached the classifier. Returning None here reproduces that.
    """
    out = {}
    for family in families:
        part = SIGNALS[family](text)
        if part is None:
            return None
        out.update(part)
    return out
