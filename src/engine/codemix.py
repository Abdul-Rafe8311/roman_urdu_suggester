"""English code-mix protection: an English word list plus conservative morphology / character-pattern checks.

Unfamiliar words are NOT assumed to be English; a word is protected only if it is in the list, is an inflection of a
listed word (stem + s/es/ed/ing/ly/er), or contains an English-only letter pattern.
"""
from __future__ import annotations

import re

# Letter patterns that are very rare in Roman Urdu transliteration but common in English.
ENGLISH_PATTERNS = re.compile(r"(tion$|sion$|ght|ck|ough|ing$|ment$|ness$|ly$|ous$|ful$|ize$|ise$|ity$|able$|ible$)")


class CodeMix:
    def __init__(self, english: set[str]):
        self.english = english

    def _stem_ok(self, w: str) -> bool:
        for suf in ("s", "es", "ed", "d", "ing", "ly", "er", "ers", "ies"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                stem = w[: -len(suf)]
                if stem in self.english or stem + "e" in self.english or (suf == "ies" and stem + "y" in self.english):
                    return True
                if len(stem) > 3 and stem[-1] == stem[-2] and stem[:-1] in self.english:  # running -> run
                    return True
        return False

    def is_english(self, word: str) -> bool:
        if word in self.english or self._stem_ok(word):
            return True
        return len(word) >= 5 and bool(ENGLISH_PATTERNS.search(word))
