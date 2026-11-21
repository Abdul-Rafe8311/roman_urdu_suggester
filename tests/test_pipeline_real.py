"""End-to-end checks with the REAL trained artifacts. Skipped automatically if training has not been run."""
import pytest

from src.seed import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/models/char_scorer.pt").exists()
                                or not (ROOT / "artifacts/models/lm.pt").exists(),
                                reason="trained artifacts not present")


@pytest.fixture(scope="module")
def real():
    from src.engine.engine import Engine
    return Engine.load()


def test_correct_sentence_unchanged(real):
    assert real.correct("mein ghar ja raha hon")["corrected"] == "mein ghar ja raha hon"


def test_typo_is_fixed(real):
    assert real.correct("mein ghr ja raha hon")["corrected"] == "mein ghar ja raha hon"


def test_variants_and_english_preserved(real):
    assert real.correct("tum kia kar rahay ho")["corrected"] == "tum kia kar rahay ho"
    assert real.correct("I am going ghar")["corrected"] == "I am going ghar"


def test_unknown_name_untouched(real):
    assert real.correct("mein Faizanullah se mila")["corrected"] == "mein Faizanullah se mila"


def test_suggestions(real):
    out = real.suggest("mein kal", "aa", 3)
    assert out and all(w.startswith("aa") for w, _ in out)
