"""One shared lexical extractor; a SEPARATE reader for historical RAW caches."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .io import ValidationError, normalize_text, parse_label, validate_id

LEXICAL_NAME = "lexical_v2"
LEXICAL_VERSION = "2.0.0"
LEXICAL_FEATURES = ("lex_ttr", "lex_hapax_ratio", "lex_yules_k", "lex_bigram_entropy")
LEXICAL_SPEC = {"name": LEXICAL_NAME, "version": LEXICAL_VERSION,
                "features": list(LEXICAL_FEATURES),
                "tokenization": "Unicode NFKC, casefold, whitespace split; punctuation retained",
                "hapax_denominator": "tokens", "bigram_entropy_base": 2,
                "minimum_tokens": 1, "single_token_bigram_entropy": 0.0,
                "text_stripping": "not implicit; selected identically for every input at the CLI"}

CACHE_SCHEMA = {
    "signal1_perplexity.jsonl": ("ppl_mean", "ppl_variance", "ppl_skewness", "ppl_kurtosis"),
    "signal2_lexical.jsonl": LEXICAL_FEATURES,
    "signal3_burstiness.jsonl": ("burst_mean_burstiness", "burst_vocab_concentration", "burst_topic_coherence"),
    "signal4_syntactic.jsonl": ("syn_depth_mean", "syn_depth_var", "syn_dep_dist_mean", "syn_sent_len_var"),
    "signal5_similarity.jsonl": ("sim_compression_ratio", "sim_trigram_repetition", "sim_para_sim_mean", "sim_para_sim_max"),
}
FULL19_FEATURES = tuple(name for names in CACHE_SCHEMA.values() for name in names)
HISTORICAL_WARNING = (
    "Full19 uses historical RAW-text cached features, NOT repaired feature extraction. "
    "Cache rows lack source-text hashes: raw-text provenance cannot be independently verified. "
    "This is a within-training historical sensitivity analysis, NOT a valid train/OOD comparison. "
    "No historical model is reused; historical caches are never used by lexical_v2."
)


def lexical_v2(text):
    words = normalize_text(text).split()
    n = len(words)
    counts = Counter(words)
    bigrams = Counter(zip(words, words[1:]))
    entropy = -math.fsum((c / (n - 1)) * math.log2(c / (n - 1)) for c in sorted(bigrams.values())) if n > 1 else 0.0
    return {"lex_ttr": len(counts) / n,
            "lex_hapax_ratio": sum(c == 1 for c in counts.values()) / n,
            "lex_yules_k": 10000.0 * (sum(c * c for c in counts.values()) - n) / (n * n),
            "lex_bigram_entropy": entropy}


def lexical_matrix(records):
    rows = sorted(records, key=lambda r: r.id)
    if not rows or len({r.id for r in rows}) != len(rows):
        raise ValidationError("lexical feature input must have unique IDs and at least one row")
    matrix = np.asarray([[f[name] for name in LEXICAL_FEATURES]
                         for f in (lexical_v2(r.text) for r in rows)], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValidationError("nonfinite lexical feature value")
    return rows, matrix


def historical_matrix(records, cache_dir):
    """Explicitly report and exclude incomplete/nonfinite vectors, NEVER impute zeros."""
    records = sorted(records, key=lambda r: r.id)
    train = {r.id: r for r in records}
    if len(train) != len(records):
        raise ValidationError("duplicate training IDs")
    signals, reports, paths = {}, {}, []
    for filename, names in CACHE_SCHEMA.items():
        path = Path(cache_dir) / filename
        paths.append(path)
        seen, valid, invalid = set(), {}, {}
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    identifier = validate_id(row.get("id"))
                    if identifier in seen:
                        raise ValidationError(f"duplicate cached ID: {identifier}")
                    seen.add(identifier)
                    label = parse_label(row.get("is_synthetic"))
                    if identifier in train and label != train[identifier].label:
                        raise ValidationError(f"cache/training label disagreement: {identifier}")
                    values, errors = [], []
                    for name in names:
                        value = row.get(name)
                        if type(value) not in (int, float) or not math.isfinite(value):
                            errors.append(name)
                        else:
                            values.append(float(value))
                    if errors:
                        invalid[identifier] = errors
                    else:
                        valid[identifier] = values
                except (ValueError, TypeError, AttributeError) as exc:
                    raise ValidationError(f"{path}:{line_number}: {exc}") from exc
        signals[filename] = valid
        reports[filename] = {"total_ids": len(seen), "valid_ids": len(valid),
                             "valid_training_ids": len(set(train) & set(valid)),
                             "missing_training_ids": sorted(set(train) - seen),
                             "invalid_features_by_id": invalid,
                             "nontraining_id_count": len(seen - set(train))}
    common = set(train)
    for signal in signals.values():
        common.intersection_update(signal)
    ordered_ids = sorted(common)
    if not ordered_ids:
        raise ValidationError("empty valid training/cache intersection")
    matrix = np.asarray([[v for filename in CACHE_SCHEMA for v in signals[filename][identifier]]
                         for identifier in ordered_ids], dtype=np.float64)
    return [train[i] for i in ordered_ids], matrix, {
        "analysis": "historical_RAW_full19", "warning": HISTORICAL_WARNING,
        "feature_names": list(FULL19_FEATURES), "training_count": len(train),
        "intersection_count": len(common), "intersection_ids": ordered_ids,
        "excluded_training_ids": sorted(set(train) - common), "signals": reports,
        "missing_value_policy": "exclude and report; never impute"}, paths