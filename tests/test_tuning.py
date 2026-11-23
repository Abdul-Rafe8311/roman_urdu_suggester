"""v6 tuning helpers: validation English list and cached prediction with the unknown-word rules."""
import importlib.util
from pathlib import Path

from src.engine.tune import build_cache, predict_cached

_spec = importlib.util.spec_from_file_location(
    "tune_engine", Path(__file__).resolve().parent.parent / "scripts" / "tune_engine.py")
tune_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tune_engine)


def test_english_val_words_disjoint_from_test_and_protection_lists(tmp_path):
    known = ["the", "and", "dealt", "delayed", "x1", "go", "turtle", "the2", "wool", "dealt", "balloon", "verbal"]
    (tmp_path / "english_known.txt").write_text("\n".join(known) + "\n")
    (tmp_path / "english_common.txt").write_text("the\nand\nwool\n")
    (tmp_path / "english_heldout.txt").write_text("dealt\ndelayed\n")
    words = tune_engine.english_val_words(tmp_path, n=3)
    # starts after the last held-out word; skips non-alpha, short, common and held-out words
    assert words == ["turtle", "balloon", "verbal"]


def test_predict_cached_with_rules_matches_decide(engine):
    rows = [(w, w, "mein") for w in ("ghr", "skul", "fone", "aaj", "office", "kiaa", "zzqx")]
    preds = predict_cached(engine, build_cache(engine, rows), engine.w, rules=True)
    assert [p for _, _, p in preds] == [engine.correct_word(w, ["mein"]) for w, _, _ in rows]
