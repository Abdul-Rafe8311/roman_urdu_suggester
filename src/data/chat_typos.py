"""Human-style chat typos for the char scorer (training data only), built from the Claude-written chat sentences.

Error types (one per noisy word, always within edit distance 2 of the clean word, since the engine's candidate
generator never looks further):
  short_form   common chat abbreviations: ke -> k, hai -> h, nahi -> ni, yaar -> yr, bohat -> bht
  drop_vowels  SMS-style: every non-initial vowel dropped (bohat -> bht) or every internal one (karna -> krna)
  drop_vowel   one non-initial vowel dropped (mera -> mra)
  missing_h    the h of an aspirate dropped (bhej -> bej, ghar -> gar, chhat -> chat)
  delete       one missing letter
  chat_ending  final e / ay / ai typed as y (mujhe -> mujhy, hai -> hy)
  keyboard     neighbouring key hit instead (fat finger) or inserted next to the intended one
  swap / double  adjacent letters swapped, one letter doubled
  none         unchanged word (teaches when not to correct)
"""
from __future__ import annotations

import random

from src.data.typos import NEIGHBORS, VOWELS, _delete, _double, _drop_vowel, _keyboard, _swap
from src.models.edit_corrector import osa_distance

SHORT_FORMS: dict[str, tuple[str, ...]] = {
    "ke": ("k",), "ki": ("k",), "ka": ("k",), "ko": ("ku", "k"), "hai": ("h", "ha", "hy"), "hain": ("hn", "hen", "hy"),
    "nahi": ("ni", "nhi", "nai"), "kya": ("kia", "ky"), "mein": ("me", "mn", "mai"), "main": ("mn", "me"),
    "yaar": ("yr", "yar"), "theek": ("thk", "thik", "theak"), "bohat": ("bht", "bhot", "boht"), "kar": ("kr",),
    "karna": ("krna",), "karo": ("kro",), "karta": ("krta",), "karti": ("krti",), "karte": ("krte",),
    "raha": ("rha",), "rahi": ("rhi",), "rahe": ("rhe",), "gaya": ("gya",), "gayi": ("gyi", "gai"), "kuch": ("kch",),
    "sath": ("sth",), "phir": ("phr", "fir"), "kyun": ("kyu", "q"), "hoon": ("hun", "hu"), "abhi": ("abi",),
    "mujhe": ("mjhe", "mujhy"), "tumhe": ("tmhe", "tumhy"), "wala": ("wla",), "wali": ("wli",),
    "bhai": ("bhae",), "aur": ("or",), "bhi": ("bi",), "pata": ("pta",), "kal": ("kl",), "jab": ("jb",), "tab": ("tb",),
    "sab": ("sb",), "tha": ("ta",), "thi": ("ti",), "lekin": ("lkn", "lekn"), "zyada": ("zada", "ziada"),
    "chahiye": ("chahye", "chaiye"), "matlab": ("mtlb",), "shukriya": ("shukria",), "bilkul": ("blkl",),
    "hamesha": ("hmesha",), "kaam": ("kam",), "baat": ("bat",), "waqt": ("wqt",), "jaldi": ("jldi",),
}
ASPIRATED = "bcdgjkpt"
WEIGHTS = {"short_form": 4.0, "drop_vowels": 2.0, "drop_vowel": 2.0, "missing_h": 1.5, "delete": 1.5,
           "chat_ending": 1.0, "keyboard": 1.5, "swap": 1.0, "double": 0.5}
UNCHANGED_FRACTION = 0.12


def drop_all_vowels(w: str, keep_final: bool) -> str:
    """bohat -> bht (keep_final=False); karna -> krna (keep_final=True). The first letter is always kept."""
    last = len(w) - 1
    return "".join(c for i, c in enumerate(w) if i == 0 or c not in VOWELS or (keep_final and i == last))


def missing_h(w: str, rng: random.Random) -> str:
    idx = [i for i in range(1, len(w)) if w[i] == "h" and w[i - 1] in ASPIRATED]
    if not idx:
        return w
    i = rng.choice(idx)
    return w[:i] + w[i + 1:]


def chat_ending(w: str, rng: random.Random) -> str:
    for suf in ("ay", "ai", "e"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return w[: -len(suf)] + "y"
    return w


def fat_finger_insert(w: str, rng: random.Random) -> str:
    idx = [i for i, c in enumerate(w) if c in NEIGHBORS]
    if not idx:
        return w
    i = rng.choice(idx)
    j = i + rng.choice((0, 1))
    return w[:j] + rng.choice(NEIGHBORS[w[i]]) + w[j:]


def corrupt_chat(word: str, rng: random.Random) -> tuple[str, str] | None:
    """(noisy, error_type) for one word, or None when no type applies within edit distance 2."""
    types = [t for t in WEIGHTS if t != "short_form" or word in SHORT_FORMS]
    for _ in range(6):
        t = rng.choices(types, [WEIGHTS[x] for x in types])[0]
        if t == "short_form":
            noisy = rng.choice(SHORT_FORMS[word])
        elif t == "drop_vowels":
            noisy = drop_all_vowels(word, keep_final=rng.random() < 0.5) if len(word) >= 4 else word
        elif t == "drop_vowel":
            noisy = _drop_vowel(word, rng) if len(word) >= 3 else word
        elif t == "missing_h":
            noisy = missing_h(word, rng)
        elif t == "delete":
            noisy = _delete(word, rng) if len(word) >= 3 else word
        elif t == "chat_ending":
            noisy = chat_ending(word, rng)
        elif t == "keyboard":
            noisy = _keyboard(word, rng) if rng.random() < 0.6 else fat_finger_insert(word, rng)
        elif t == "swap":
            noisy = _swap(word, rng)
        else:
            noisy = _double(word, rng)
        # only the listed short forms (k, h, q) may be a single letter
        if noisy != word and (len(noisy) >= 2 or t == "short_form") and osa_distance(noisy, word, 2) <= 2:
            return noisy, t
    return None


def make_chat_pairs(sentences: list[str], vocab: set[str], per_sentence: int, seed: int,
                    context_len: int = 4) -> list[tuple]:
    """(noisy, clean, error_type, prev_words) rows; clean words are in-vocabulary words of at least 2 letters."""
    rng = random.Random(seed)
    rows: list[tuple] = []
    for s in sentences:
        w = s.split()
        cand = [i for i, x in enumerate(w) if x in vocab and len(x) >= 2]
        for i in rng.sample(cand, min(per_sentence, len(cand))):
            prev = " ".join(w[max(0, i - context_len):i])
            if rng.random() < UNCHANGED_FRACTION:
                rows.append((w[i], w[i], "none", prev))
                continue
            res = corrupt_chat(w[i], rng)
            if res is not None:
                rows.append((res[0], w[i], res[1], prev))
    return rows
