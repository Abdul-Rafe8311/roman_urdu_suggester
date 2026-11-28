"""Chat-style typo generator (src/data/chat_typos.py) and the synthetic-data overlap filter."""
import random

from src.data.chat_typos import SHORT_FORMS, chat_ending, corrupt_chat, drop_all_vowels, make_chat_pairs, missing_h
from src.models.edit_corrector import osa_distance


def test_sms_vowel_drops():
    assert drop_all_vowels("bohat", keep_final=False) == "bht"
    assert drop_all_vowels("karna", keep_final=True) == "krna"
    assert drop_all_vowels("abbu", keep_final=False) == "abb"   # first letter always kept


def test_missing_h_and_endings():
    rng = random.Random(0)
    assert missing_h("bhej", rng) == "bej"
    assert missing_h("ghar", rng) == "gar"
    assert missing_h("raha", rng) == "raha"   # 'ah' is not an aspirate
    assert chat_ending("mujhe", rng) == "mujhy"
    assert chat_ending("kaisay", rng) == "kaisy"
    assert chat_ending("hai", rng) == "hai"   # too short; hai -> hy is a listed short form instead


def test_corruptions_stay_within_candidate_distance():
    rng = random.Random(1)
    for w in ["bohat", "karna", "ghar", "zindagi", "mujhe", "hai", "nahi", "ke", "tamatar", "chahiye"]:
        for _ in range(30):
            res = corrupt_chat(w, rng)
            if res is None:
                continue
            noisy, t = res
            assert noisy != w and osa_distance(noisy, w, 2) <= 2
            assert len(noisy) >= 2 or (t == "short_form" and noisy in SHORT_FORMS[w])


def test_make_chat_pairs_uses_vocab_words_only():
    vocab = {"main", "ghar", "ja", "raha", "hoon"}
    rows = make_chat_pairs(["main ghar ja raha hoon", "xyzzy qwerty"], vocab, per_sentence=10, seed=3)
    assert rows and all(clean in vocab for _, clean, _, _ in rows)
    assert all(len(r) == 4 for r in rows)
