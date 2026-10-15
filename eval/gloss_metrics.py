# -*- coding: utf-8 -*-
"""Metrics for text-to-gloss translation.

Why several metrics rather than one. Gloss sequences are short (3-6 tokens), so
a single wrong token moves any percentage a long way, and different metrics fail
in different directions:

  Exact match   strictest and most interpretable, but brutal on short sequences
                and gives no partial credit. Report it, do not optimise it.
  WER           standard in sign-language translation work, so it is what makes
                your results comparable to published numbers. Counts insertions,
                deletions and substitutions, so it is sensitive to word order.
  BLEU          also standard in the literature. On 3-6 token sequences BLEU-4
                is near-meaningless because 4-grams barely exist, so report
                BLEU-1 and BLEU-2 alongside and say why.
  Token F1      order-insensitive. Comparing F1 against WER separates lexical
                errors (wrong sign chosen) from ordering errors (right signs,
                wrong order). That distinction is what tells you whether to fix
                the lexicon or fix the rules.
  Coverage      the share of input words the lexicon handled without falling
                back to fingerspelling. In a 52-sign vocabulary this is the
                number that actually limits system usefulness.

All functions take lists of token lists and return plain floats, so they can be
called from a notebook as easily as from run_gloss_eval.py.
"""
import math
from collections import Counter
from typing import List, Sequence


# --- edit distance -----------------------------------------------------------
def _levenshtein(ref: Sequence[str], hyp: Sequence[str]):
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,        # deletion
                          d[i][j - 1] + 1,        # insertion
                          d[i - 1][j - 1] + cost)  # substitution
    return d[n][m]


def wer(refs: List[Sequence[str]], hyps: List[Sequence[str]]) -> float:
    """Corpus-level word error rate: total edits / total reference tokens."""
    edits = sum(_levenshtein(r, h) for r, h in zip(refs, hyps))
    total = sum(len(r) for r in refs)
    return edits / total if total else 0.0


def exact_match(refs, hyps) -> float:
    if not refs:
        return 0.0
    return sum(1 for r, h in zip(refs, hyps) if list(r) == list(h)) / len(refs)


# --- token-level P/R/F1 ------------------------------------------------------
def token_prf(refs, hyps):
    """Multiset precision, recall and F1, ignoring order."""
    tp = fp = fn = 0
    for r, h in zip(refs, hyps):
        rc, hc = Counter(r), Counter(h)
        overlap = sum((rc & hc).values())
        tp += overlap
        fp += sum(hc.values()) - overlap
        fn += sum(rc.values()) - overlap
    p = tp / (tp + fp) if tp + fp else 0.0
    rcl = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rcl / (p + rcl) if p + rcl else 0.0
    return p, rcl, f1


# --- BLEU --------------------------------------------------------------------
def _ngrams(seq, n):
    return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


def bleu(refs, hyps, max_n: int = 4) -> float:
    """Corpus BLEU with add-one smoothing on higher-order n-grams.

    Smoothing matters here: without it a single sentence lacking any matching
    4-gram drives corpus BLEU-4 to zero, which is uninformative on sequences
    this short.
    """
    precisions = []
    for n in range(1, max_n + 1):
        match = total = 0
        for r, h in zip(refs, hyps):
            rg, hg = _ngrams(r, n), _ngrams(h, n)
            match += sum((rg & hg).values())
            total += max(sum(hg.values()), 0)
        if total == 0:
            precisions.append(0.0)
        elif n == 1:
            precisions.append(match / total)
        else:
            precisions.append((match + 1) / (total + 1))   # smoothing
    if min(precisions) <= 0:
        geo = 0.0
    else:
        geo = math.exp(sum(math.log(p) for p in precisions) / max_n)

    ref_len = sum(len(r) for r in refs)
    hyp_len = sum(len(h) for h in hyps)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len) if hyp_len else 0.0
    return bp * geo


def bleu_n(refs, hyps, n: int) -> float:
    return bleu(refs, hyps, max_n=n)


# --- error breakdown ---------------------------------------------------------
def error_breakdown(refs, hyps):
    """Split total edits into substitutions, insertions and deletions.

    The ratio tells you where to spend effort: mostly substitutions means the
    lexicon is wrong, mostly insertions means rules are firing that should not,
    mostly deletions means coverage gaps.
    """
    sub = ins = dele = 0
    for ref, hyp in zip(refs, hyps):
        n, m = len(ref), len(hyp)
        d = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            d[i][0] = i
        for j in range(m + 1):
            d[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if ref[i - 1] == hyp[j - 1] else 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (
                    0 if ref[i - 1] == hyp[j - 1] else 1):
                if ref[i - 1] != hyp[j - 1]:
                    sub += 1
                i, j = i - 1, j - 1
            elif i > 0 and d[i][j] == d[i - 1][j] + 1:
                dele += 1
                i -= 1
            else:
                ins += 1
                j -= 1
    return {"substitutions": sub, "insertions": ins, "deletions": dele}


def summarise(refs, hyps):
    p, r, f1 = token_prf(refs, hyps)
    return {
        "sentences": len(refs),
        "exact_match": round(exact_match(refs, hyps), 4),
        "wer": round(wer(refs, hyps), 4),
        "bleu1": round(bleu_n(refs, hyps, 1), 4),
        "bleu2": round(bleu_n(refs, hyps, 2), 4),
        "bleu4": round(bleu_n(refs, hyps, 4), 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        **error_breakdown(refs, hyps),
    }
