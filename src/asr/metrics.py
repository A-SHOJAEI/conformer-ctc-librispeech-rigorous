from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass
class ErrorStats:
    edits: int
    ref_length: int


@dataclass
class BootstrapResult:
    ci_low: float
    ci_high: float
    p_value: float
    mean_diff: float


def _levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            if x == y:
                cur.append(prev[j - 1])
            else:
                cur.append(1 + min(prev[j], cur[j - 1], prev[j - 1]))
        prev = cur
    return prev[-1]


def _tokenize_words(text: str) -> List[str]:
    return [w for w in text.strip().split() if w]


def _tokenize_chars(text: str) -> List[str]:
    return list(text.replace(" ", ""))


def corpus_error_rate(references: Sequence[str], hypotheses: Sequence[str], level: str = "word") -> float:
    stats = corpus_error_stats(references, hypotheses, level=level)
    if stats.ref_length == 0:
        return 0.0
    return stats.edits / stats.ref_length


def corpus_error_stats(references: Sequence[str], hypotheses: Sequence[str], level: str = "word") -> ErrorStats:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have identical lengths")

    edits = 0
    ref_len = 0
    for ref, hyp in zip(references, hypotheses):
        if level == "word":
            ref_toks = _tokenize_words(ref)
            hyp_toks = _tokenize_words(hyp)
        elif level == "char":
            ref_toks = _tokenize_chars(ref)
            hyp_toks = _tokenize_chars(hyp)
        else:
            raise ValueError(f"Unsupported level: {level}")

        edits += _levenshtein_distance(ref_toks, hyp_toks)
        ref_len += len(ref_toks)

    return ErrorStats(edits=edits, ref_length=ref_len)


def paired_bootstrap_wer(
    references: Sequence[str],
    hyp_a: Sequence[str],
    hyp_b: Sequence[str],
    n_samples: int = 1000,
    seed: int = 1337,
) -> BootstrapResult:
    if not (len(references) == len(hyp_a) == len(hyp_b)):
        raise ValueError("All sequences must have identical lengths.")

    n = len(references)
    if n == 0:
        return BootstrapResult(ci_low=0.0, ci_high=0.0, p_value=1.0, mean_diff=0.0)

    rng = random.Random(seed)
    diffs: List[float] = []

    for _ in range(n_samples):
        idxs = [rng.randrange(n) for _ in range(n)]
        ref_s = [references[i] for i in idxs]
        a_s = [hyp_a[i] for i in idxs]
        b_s = [hyp_b[i] for i in idxs]

        wer_a = corpus_error_rate(ref_s, a_s, level="word")
        wer_b = corpus_error_rate(ref_s, b_s, level="word")
        diffs.append(wer_b - wer_a)

    arr = np.asarray(diffs)
    ci_low = float(np.percentile(arr, 2.5))
    ci_high = float(np.percentile(arr, 97.5))
    p_value = float(np.mean(arr <= 0.0))

    return BootstrapResult(
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        mean_diff=float(arr.mean()),
    )


def summarize_split_metrics(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]:
    return {
        "wer": float(corpus_error_rate(references, hypotheses, level="word")),
        "cer": float(corpus_error_rate(references, hypotheses, level="char")),
        "num_utterances": float(len(references)),
    }
