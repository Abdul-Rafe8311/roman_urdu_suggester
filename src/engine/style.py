"""Lightweight spelling-style preferences (no accounts, no persistence).

A style is a dict {form: preferred_form} supplied per request (e.g. {"kya": "kia"} means: this user writes
"kia"). It can also be learned inside one request/session from the words the user has already typed.
Groups of interchangeable spellings come from the variant map; the learner needs a form to be used at least
`min_uses` times before it overrides the group's default.
"""
from __future__ import annotations

import collections


class StyleProfile:
    def __init__(self, explicit: dict[str, str] | None = None, groups: dict[str, str] | None = None, min_uses: int = 2):
        """`groups` maps variant -> canonical; both forms of a pair belong to the same group."""
        self.explicit = dict(explicit or {})
        self.canon = dict(groups or {})
        self.min_uses = min_uses
        self.uses: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def _group(self, w: str) -> str:
        return self.canon.get(w, w)

    def observe(self, words: list[str]) -> None:
        for w in words:
            g = self._group(w)
            if g in self.canon.values() or w in self.canon:
                self.uses[g][w] += 1

    def preferred(self, word: str) -> str:
        """The form of `word`'s group this user prefers (word itself when no preference is known)."""
        if word in self.explicit:
            return self.explicit[word]
        g = self._group(word)
        if g in self.explicit:  # preference stated on the canonical form
            return self.explicit[g]
        c = self.uses.get(g)
        if c:
            form, n = c.most_common(1)[0]
            if n >= self.min_uses and n > c.get(word, 0):
                return form
        return word

    def is_preferred(self, word: str) -> bool:
        return self.preferred(word) == word and (word in self.explicit.values() or self._learned(word))

    def _learned(self, word: str) -> bool:
        c = self.uses.get(self._group(word))
        return bool(c) and c.most_common(1)[0][0] == word and c[word] >= self.min_uses
