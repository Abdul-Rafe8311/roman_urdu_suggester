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


def test_short_form_k_uses_the_next_words(real):
    def top(text):
        return real.correct(text)["suggestions"][0]["options"][0]["word"]

    assert top("ali k kitaab") == "ki"         # feminine noun
    assert top("ali k saath") == "ke"          # compound postposition ke saath
    assert top("ali k ghar hai") == "ka"       # nominative
    assert top("ali k ghar mein") == "ke"      # oblique before a postposition
    # bare "ali k ghar": the training text has no sentence ending in "ka/ke ghar", so it backs off to the next word
    # alone (ke ghar 767 vs ka ghar 187) and ranks ke first; ka is still offered
    assert [o["word"] for o in real.correct("ali k ghar")["suggestions"][0]["options"]][:2] == ["ke", "ka"]
    assert real.correct("ali k ghar")["corrected"] == "ali k ghar"   # never applied
