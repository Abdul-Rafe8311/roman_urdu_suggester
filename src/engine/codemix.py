"""English code-mix protection: an English word list plus conservative morphology / character-pattern checks.

Unfamiliar words are NOT assumed to be English; a word is protected only if it is in the list, is an inflection of a
listed word (stem + s/es/ed/ing/ly/er), or contains an English-only letter pattern.
"""
from __future__ import annotations

import re

# Letter patterns that are very rare in Roman Urdu transliteration but common in English.
ENGLISH_PATTERNS = re.compile(r"(tion$|sion$|ght|ck|ough|ing$|ment$|ness$|ly$|ous$|ful$|ize$|ise$|ity$|able$|ible$)")


# Short English words collide with Roman Urdu typos (men/mein, he/hue, san/sab). Words of <= 3 letters are therefore
# protected only if they are core function words, or if the previous word is clearly English.
SHORT_ENGLISH = set("""the and for you are but not all can was she who why yes how its has had his her our out new now get got
let say see one two any big boy day did end far few fun guy job key kid lot man may own put run sir sun too try use way won bye god
ok hi hey pls plz i a am is to of in on at it as by do go if my""".split())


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

    def is_english(self, word: str, prev: str | None = None) -> bool:
        """`prev` is the previous word (if any); it lets short words inherit English context."""
        if len(word) <= 3:
            if word in SHORT_ENGLISH and word in self.english:
                return True
            return bool(prev) and len(prev) >= 4 and self.is_english(prev) and word in self.english
        if word in self.english or self._stem_ok(word):
            return True
        return len(word) >= 5 and bool(ENGLISH_PATTERNS.search(word))
