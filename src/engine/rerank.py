"""Candidate reranking: combine char-scorer logit, word frequency and LM context score into a posterior.

Candidate 0 is always the original (identity) form, so "keep" competes with every correction on equal terms:
    score_i = w_char * char_i + w_freq * logfreq_i + w_ctx * ctx_i + style_bonus * [i is the user's preferred form]
              + w_ins * [noisy is a subsequence of candidate i, i.e. explained by dropped letters only]
              + w_fw * [candidate i is a frequent 2-letter function word and the noisy word has <= 3 letters]
              + w_asp * [candidate i is the noisy word with a dropped aspirate h restored, gar -> ghar]
              + sum_k w_k * extra_ik   (v5, EXTRA: edit distance 1/2, length difference, identity biases)
    posterior = softmax(score)
The v5 weights (and char/freq/ctx/ins/asp) can be fitted on training-split typo pairs (src/engine/learn.py);
thresholds stay validation-tuned.
A correction is made only when the best non-identity candidate has the top score AND its posterior >= threshold.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Weights:
    char: float = 1.0
    freq: float = 0.2
    ctx: float = 0.5
    style: float = 1.0
    tau_unknown: float = 0.8   # confidence needed to change an out-of-vocabulary word
    tau_known: float = 0.97    # confidence needed to change a rare in-vocabulary word
    rare_count: int = 50       # in-vocab words at or above this count are never touched (unless abbreviation rule)
    # v2 (defaults reproduce v1 behaviour):
    ins: float = 0.0           # bonus for candidates that explain the noisy word by dropped letters only (delete typos)
    tau_short: float = 1.01    # confidence needed to change a 2-letter word (>1 = never; v1 behaviour)
    abbrev_ratio: float = 0.0  # >0: a frequent word is still a correction target when a word it is an abbreviation
    #                            of (same letters + 1-2 inserted) is >= abbrev_ratio times more frequent (krna -> karna)
    pair_margin: float = 0.0   # >0: a configured context pair (nai -> nahi) is rewritten when the LM log-prob margin
    #                            log p(target | prev) - log p(word | prev) is >= pair_margin (0 = rule off)
    # v4 (defaults reproduce v3 behaviour):
    fw: float = 0.0            # bonus for frequent 2-letter function words (ki, ka, ne, ko) as candidates of words of
    #                            <= 3 letters (kix -> ki, ku -> ko); the LM context term then decides which one
    asp: float = 0.0           # bonus for restoring a dropped aspirate h after b/c/d/g/j/k/p/t (gar -> ghar)
    tau_abbrev: float = 0.0    # confidence needed to change a rare in-vocabulary word that is a truncation of a much
    #                            more frequent word (abbrev ratio >= abbrev_ratio, baa -> baad); 0 = use tau_known
    abbrev_margin: float = 0.0 # tau_abbrev applies only if the LM prefers the correction over the typed word by at
    #                            least this many nats given the previous words (ke baa -> baad; not boht -> bohat)
    tau_rare_ctx: float = 0.0  # v5: confidence needed to change any rare in-vocabulary word when the LM prefers the
    rare_margin: float = 0.0   #     correction by >= rare_margin nats (tara -> tarha, pela -> pehla); 0 = off
    # v7 (default reproduces v6): chat short forms with dropped vowels (krna -> karna, krta -> karta, chcha -> chacha)
    tau_abbrev_weak: float = 0.0  # confidence needed to expand such a truncation when the LM context does not clear
    #                               abbrev_margin (often there is no context at all); 0 = use tau_known as before
    tau_extra: float = 0.0        # v7: minimum confidence to change a word INTO an extra correction-dictionary word
    #                               (English list / chat words, dictionary.py); 0 = the ordinary thresholds
    # v8 (defaults reproduce v7): chat skeletons (bhot -> bohot, not bhoot)
    skel: float = 0.0             # bonus for a candidate the typed word is a chat skeleton of (splits_clusters) ...
    skel_margin: float = 0.0      # ... when its LM context score is >= that of its main rival (the best-scoring
    #                               non-skeleton candidate before the bonus) plus skel_margin nats; needs use_ctx
    # v9 (default reproduces v8)
    distrust_extra_ctx: float = 0.0  # 1: when the TYPED word is an extra-dictionary word the LM cannot score, its
    #                                  context margin is an artefact of the fixed extra_ctx, so it never lowers the
    #                                  threshold (tau_rare_ctx, tau_abbrev); mehnga -> mehngay
    # v5 learned features (see EXTRA); 0 reproduces v4
    ed1: float = 0.0           # candidate at edit distance 1
    ed2: float = 0.0           # candidate at edit distance 2
    lendiff: float = 0.0       # len(candidate) - len(noisy)
    id_known: float = 0.0      # bias for keeping an in-vocabulary word (identity row)
    id_unknown: float = 0.0    # bias for keeping an out-of-vocabulary word (identity row)
    id_short: float = 0.0      # extra bias for keeping a 2-letter word (identity row)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "Weights":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


EXTRA = ("ed1", "ed2", "lendiff", "id_known", "id_unknown", "id_short")   # columns of Features.extra


@dataclass
class Features:
    """Per-word candidate features. Row 0 is the identity candidate."""
    candidates: list[str]
    char: np.ndarray
    freq: np.ndarray
    ctx: np.ndarray
    preferred: np.ndarray = field(default=None)  # 1.0 where the candidate is the user's preferred spelling
    ins: np.ndarray = field(default=None)        # 1.0 where noisy is a strict subsequence of the candidate
    fw: np.ndarray = field(default=None)         # 1.0 where the candidate is a frequent 2-letter function word
    asp: np.ndarray = field(default=None)        # 1.0 where the candidate restores a dropped aspirate h
    extra: np.ndarray = field(default=None)      # (n_candidates, len(EXTRA)) v5 features
    is_extra: np.ndarray = field(default=None)   # True where the candidate comes from the extra dictionary (v7)
    skel: np.ndarray = field(default=None)       # 1.0 where the noisy word is a chat skeleton of the candidate (v8)


def restores_vowels(word: str, cand: str) -> bool:
    """True if `cand` is `word` with one or more vowels inserted and nothing else (krna -> karna, chcha -> chacha)."""
    if len(cand) <= len(word):
        return False
    i = 0
    for ch in cand:
        if i < len(word) and ch == word[i]:
            i += 1
        elif ch not in VOWELS:
            return False
    return i == len(word)


VOWELS = frozenset("aeiou")


def skeleton_support(f: Features, margin: float, score: np.ndarray) -> np.ndarray:
    """1.0 for skeleton candidates whose LM context score beats their main rival by >= margin nats, else 0.0. The
    rival is the non-skeleton candidate (identity excluded) with the highest `score` before the bonus, i.e. the
    correction that would otherwise compete with it (bhot: bhoot, not an unrelated short word such as bhi)."""
    out = np.zeros(len(f.candidates))
    rivals = [j for j in range(1, len(f.candidates)) if not f.skel[j]]
    rival_ctx = f.ctx[max(rivals, key=lambda j: score[j])] if rivals else -np.inf
    for j in range(1, len(f.candidates)):
        if f.skel[j] and f.ctx[j] - rival_ctx >= margin:
            out[j] = 1.0
    return out


_DOUBLE = re.compile(r"(.)\1+")
_CHAT_END = re.compile(r"(ay|(?<=[^aeiou])y)$")
_INFLECTION = re.compile(r"(ein|ay|ey|ai|en|on|a|e|i|o)$")


def form_key(w: str) -> str:
    """Spelling key: long vowels ee -> i, oo -> u, doubled letters collapsed, chat ending -y / -ay = -e."""
    return _CHAT_END.sub("e", _DOUBLE.sub(r"\1", w.replace("ee", "i").replace("oo", "u")))


def other_form(word: str, cand: str) -> bool:
    """True if `cand` is the same word as `word` in another valid form: a spelling variant (aitbar / aitbaar,
    achha / acha) or another inflection of the same stem (mehnga / mehngay / mehngi, bhej / bheja). Stems must keep
    >= 3 letters, so short different words (kar / kara is allowed as a pair, bat / bata too) are judged by the caller."""
    if word == cand:
        return False
    if form_key(word) == form_key(cand):
        return True
    a, b = _INFLECTION.sub("", word), _INFLECTION.sub("", cand)
    return len(a) >= 3 and form_key(a) == form_key(b)


def splits_clusters(word: str, cand: str) -> bool:
    """True if `cand` is `word` with vowels inserted and every inserted vowel sits between two consonants: the chat
    skeleton spellings krna -> karna, bht -> bohat, agr -> agar. Not vowel lengthening (bat -> baat, pas -> paas) and
    not a dropped final vowel (rah -> raha), which are ordinary typos or valid spelling variants."""
    if len(cand) <= len(word):
        return False
    i, ins = 0, []
    for j, ch in enumerate(cand):
        if i < len(word) and ch == word[i]:
            i += 1
        elif ch in VOWELS:
            ins.append(j)
        else:
            return False
    return i == len(word) and all(0 < j < len(cand) - 1 and cand[j - 1] not in VOWELS and cand[j + 1] not in VOWELS
                                  for j in ins)


def is_subsequence(a: str, b: str) -> bool:
    it = iter(b)
    return all(ch in it for ch in a)


def posterior(f: Features, w: Weights, use_ctx: bool = True, use_style: bool = True) -> np.ndarray:
    s = w.char * f.char + w.freq * f.freq
    if w.ins and f.ins is not None:
        s = s + w.ins * f.ins
    if w.fw and f.fw is not None:
        s = s + w.fw * f.fw
    if w.asp and f.asp is not None:
        s = s + w.asp * f.asp
    if f.extra is not None:
        v = np.array([getattr(w, k) for k in EXTRA])
        if v.any():
            s = s + f.extra @ v
    if use_ctx:
        s = s + w.ctx * f.ctx
    if use_style and f.preferred is not None:
        s = s + w.style * f.preferred
    if w.skel and use_ctx and f.skel is not None and f.skel[1:].any():
        s = s + w.skel * skeleton_support(f, w.skel_margin, s)
    s = s - s.max()
    p = np.exp(s)
    return p / p.sum()


def threshold(w: Weights, known: bool, short: bool = False, abbrev: bool = False) -> float:
    if short:
        return w.tau_short
    if known:
        return w.tau_abbrev if (abbrev and w.tau_abbrev > 0) else w.tau_known
    return w.tau_unknown


def choose(f: Features, w: Weights, known: bool, use_ctx: bool = True, use_style: bool = True,
           tau: float | None = None, short: bool = False, abbrev: bool = False) -> tuple[str, float]:
    """Return (output word, confidence). Output is the original unless a correction clears the threshold."""
    if len(f.candidates) < 2:
        return f.candidates[0], 1.0
    p = posterior(f, w, use_ctx, use_style)
    best = 1 + int(np.argmax(p[1:]))
    thr = tau if tau is not None else threshold(w, known, short, abbrev)
    # v9: no LM score for the typed word -> its context margin is not evidence
    ctx_ok = use_ctx and not (w.distrust_extra_ctx > 0 and f.is_extra is not None and f.is_extra[0])
    if tau is None and abbrev and known and not short and w.tau_abbrev > 0 and \
            (not ctx_ok or f.ctx[best] - f.ctx[0] < w.abbrev_margin):
        # truncation threshold needs context support, except for dropped-vowel chat forms (v7, tau_abbrev_weak)
        weak = w.tau_abbrev_weak > 0 and restores_vowels(f.candidates[0], f.candidates[best])
        thr = w.tau_abbrev_weak if weak else w.tau_known
    if tau is None and known and not short and w.tau_rare_ctx > 0 and ctx_ok and \
            f.ctx[best] - f.ctx[0] >= w.rare_margin:
        thr = min(thr, w.tau_rare_ctx)   # rare word, but the context clearly prefers the correction
    if w.tau_extra > 0 and f.is_extra is not None and f.is_extra[best]:
        thr = max(thr, w.tau_extra)
    if p[best] >= thr and p[best] > p[0]:
        return f.candidates[best], float(p[best])
    return f.candidates[0], float(p[0])
