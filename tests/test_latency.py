from src.eval.latency import inject_typos


def test_inject_typos_replaces_only_known_words_and_counts():
    rows = [("ghr", "ghar", "delete", ""), ("ja", "ja", "keep", "")]   # unchanged rows are never injected
    out, per_sent = inject_typos(["mein ghar ja", "ghar ghar"], rows, rate=1.0)
    assert out == ["mein ghr ja", "ghr ghr"]
    assert per_sent == 1.5


def test_inject_typos_rate_zero_is_identity():
    out, per_sent = inject_typos(["mein ghar ja"], [("ghr", "ghar", "delete", "")], rate=0.0)
    assert out == ["mein ghar ja"] and per_sent == 0
