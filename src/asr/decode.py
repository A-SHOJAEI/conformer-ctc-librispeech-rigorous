from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import torch

from asr.tokenizer import Tokenizer


NEG_INF = -1e9


def _logsumexp(a: float, b: float) -> float:
    if a <= NEG_INF:
        return b
    if b <= NEG_INF:
        return a
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, blank_id: int) -> List[List[int]]:
    # log_probs: [B, T, V]
    best = torch.argmax(log_probs, dim=-1)
    batch_tokens: List[List[int]] = []
    for seq, length in zip(best.tolist(), lengths.tolist()):
        out: List[int] = []
        prev = None
        for idx in seq[: int(length)]:
            if idx == blank_id:
                prev = idx
                continue
            if prev == idx:
                continue
            out.append(idx)
            prev = idx
        batch_tokens.append(out)
    return batch_tokens


def ctc_prefix_beam_search(
    log_probs: torch.Tensor,
    blank_id: int,
    beam_size: int = 8,
) -> List[int]:
    # log_probs: [T, V]
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(log_probs.size(0)):
        next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        step = log_probs[t]
        topv, topi = torch.topk(step, k=min(beam_size * 2, step.numel()))

        for prefix, (p_blank, p_non_blank) in beams.items():
            prefix_total = _logsumexp(p_blank, p_non_blank)

            # Extend with blank
            p = prefix_total + float(step[blank_id].item())
            nb_blank, nb_non_blank = next_beams.get(prefix, (NEG_INF, NEG_INF))
            next_beams[prefix] = (_logsumexp(nb_blank, p), nb_non_blank)

            for logp, token in zip(topv.tolist(), topi.tolist()):
                if token == blank_id:
                    continue
                end = prefix[-1] if prefix else None
                new_prefix = prefix + (token,)

                if token == end:
                    # Either continue repetition or transition from blank.
                    repeat_p = p_non_blank + logp
                    nb_blank, nb_non_blank = next_beams.get(prefix, (NEG_INF, NEG_INF))
                    next_beams[prefix] = (nb_blank, _logsumexp(nb_non_blank, repeat_p))

                    trans_p = p_blank + logp
                    nb_blank, nb_non_blank = next_beams.get(new_prefix, (NEG_INF, NEG_INF))
                    next_beams[new_prefix] = (nb_blank, _logsumexp(nb_non_blank, trans_p))
                else:
                    trans_p = prefix_total + logp
                    nb_blank, nb_non_blank = next_beams.get(new_prefix, (NEG_INF, NEG_INF))
                    next_beams[new_prefix] = (nb_blank, _logsumexp(nb_non_blank, trans_p))

        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_size]
        )

    best_prefix = max(beams.items(), key=lambda kv: _logsumexp(kv[1][0], kv[1][1]))[0]
    return list(best_prefix)


def decode_batch(
    log_probs: torch.Tensor,
    lengths: torch.Tensor,
    tokenizer: Tokenizer,
    strategy: str,
    beam_size: int,
) -> List[str]:
    blank_id = tokenizer.blank_id
    decoded: List[str] = []

    if strategy == "greedy":
        token_seqs = ctc_greedy_decode(log_probs, lengths=lengths, blank_id=blank_id)
        for tokens in token_seqs:
            text = tokenizer.decode(tokens)
            decoded.append(text)
        return decoded

    if strategy == "beam":
        for lp, length in zip(log_probs, lengths.tolist()):
            seq = ctc_prefix_beam_search(lp[: int(length)], blank_id=blank_id, beam_size=beam_size)
            decoded.append(tokenizer.decode(seq))
        return decoded

    raise ValueError(f"Unsupported decode strategy: {strategy}")
