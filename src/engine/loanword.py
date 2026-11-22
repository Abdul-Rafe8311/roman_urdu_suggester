"""Unknown-word rules that reach beyond SymSpell's edit distance: English loanwords and long-vowel spellings.

Loanwords: Roman Urdu writers spell English words phonetically (skul -> school, stesan -> station, labrary -> library),
often 3+ edits from the English spelling, so the edit-distance candidates never contain the right word. An English
word from the protection list is proposed when it has the same consonant skeleton as the typed word and is at most 2
edits away after normalising common transliteration patterns (sch -> sk, oo -> u, tion -> san, ...).

Long vowels: an unknown word that becomes a frequent vocabulary word by lengthening one vowel (bazar -> bazaar,
dewar -> deewar) is that word; frequency alone would otherwise pick a commoner 1-edit neighbour (bazar -> nazar).
"""
from __future__ import annotations

import re
from collections import defaultdict

from src.models.edit_corrector import osa_distance

_SKEL = [("tion", "sn"), ("sion", "sn"), ("sch", "sk"), ("sh", "s"), ("ph", "f"), ("ck", "k"), ("th", "t"), ("q", "k"),
         ("x", "ks")]
_NORM = [("tion", "san"), ("sion", "san"), ("sch", "sk"), ("sh", "s"), ("ph", "f"), ("ck", "k"), ("oo", "u"),
         ("ee", "i"), ("q", "k"), ("x", "ks"), ("w", "v")]
_LONG = {"a": "aa", "e": "ee", "i": "ee", "o": "oo", "u": "oo"}


def _soft_c(w: str) -> str:
    return re.sub(r"c(?=[eiy])", "s", w).replace("c", "k")


def skeleton(w: str) -> str:
    """First letter (V for a vowel) + remaining consonants, with vowels, h, w, y dropped and repeats collapsed."""
    for a, b in _SKEL:
        w = w.replace(a, b)
    w = _soft_c(w)
    s = ("V" if w[0] in "aeiouy" else w[0]) + re.sub(r"[aeiouyhw]", "", w[1:])
    return re.sub(r"(.)\1+", r"\1", s)


def normalise(w: str) -> str:
    """Spelling with common English/Roman Urdu transliteration differences removed (school -> skul)."""
    for a, b in _NORM:
        w = w.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", _soft_c(w))


class Loanwords:
    def __init__(self, english: set[str], english_known: set[str]):
        """`english`: candidate targets (the protection list). `english_known`: a larger English lexicon; a typed word
        found there is a real English word and is never rewritten into a different one (patent -> patient)."""
        self.known = english_known
        self.by_skel: dict[str, list[str]] = defaultdict(list)
        for w in sorted(english):
            if len(w) >= 5 and len(skeleton(w)) >= 3:
                self.by_skel[skeleton(w)].append(w)

    def target(self, word: str) -> tuple[str, int] | None:
        """(English word, normalised distance) for a typed word, or None if there is no unambiguous close match."""
        if len(word) < 4 or word in self.known:
            return None
        nw = normalise(word)
        c = sorted((osa_distance(nw, normalise(e), 9), e) for e in self.by_skel.get(skeleton(word), ()))
        # 1 normalised edit below 8 letters, 2 from 8 (len//3 let shikat -> scott and rulaata -> relate through)
        if not c or c[0][0] > min(2, len(word) // 4) or (len(c) > 1 and c[1][0] == c[0][0]):
            return None
        return c[0][1], c[0][0]

    def beats(self, word: str, target: str, dist: int, base: str, base_count: int, rare_count: int) -> bool:
        """Override the reranker only if it kept the word, or chose a rare word that is farther than the English one."""
        if base == word:
            return True
        return base_count < rare_count and dist < osa_distance(normalise(word), normalise(base), 9)


def long_vowel(word: str, freq: dict[str, int], min_count: int) -> str | None:
    """Most frequent vocabulary word (count >= min_count) equal to `word` with one vowel lengthened, or None."""
    outs = [word[:i] + _LONG[ch] + word[i + 1:] for i, ch in enumerate(word) if ch in _LONG]
    return max((c for c in outs if freq.get(c, 0) >= min_count), key=freq.__getitem__, default=None)
