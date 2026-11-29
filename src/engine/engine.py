"""The correction engine: decision flow over vocabulary, variants, English protection, candidates, and context.

Decision flow for each word (first match wins):
  1. empty / non-alphabetic / 1 letter, or shorter than `min_len` while short-word correction is off -> keep
     (1-letter chat short forms with several readings, e.g. k = ki / ke / ka, are kept but returned by `correct` as
     suggestions ranked by the LM given the previous words plus, when there is a next word, how often each reading
     precedes the next one or two words in the training text: engine.short_form_options, short_forms.py)
  2. common English word or English-looking pattern          -> keep            (use_codemix)
  3. approved (reviewed=1) spelling variant                  -> keep            (use_variants)
  3a. chat skeleton spelling (krna, krta, bht: a frequent word that is a much more frequent word with vowels removed
     from inside consonant clusters; engine_config.json "short_spelling") -> keep, and `correct` offers the full
     spelling(s) as suggestions (karna, karta, bohat) instead of changing the word. A rarer skeleton spelling that
     the engine keeps anyway (bht) gets the same suggestion; that never changes a correction.
  3b. protected extra correction-dictionary word typed exactly -> keep (engine_config.json
     "valid_forms".protect_extra: "chat" = the synthetic-chat words such as mehnga, bhej, achha; "all" = also the
     English list, whose short words are often hit by typos of other words)
  3c. configured context pair (engine.context_pairs, e.g. nai -> nahi, bai -> bhai): rewrite to the target when the
     LM prefers it by >= pair_margin nats given the previous words, unless the user's style prefers the typed form
  4. in-vocabulary and count >= rare_count                   -> keep, unless it is an abbreviation of a much more
     frequent word (same letters plus 1-2 inserted, >= abbrev_ratio times as frequent, e.g. krna -> karna)
  5. otherwise generate edit-distance candidates (distance 1 for 2-letter words) and rerank (char scorer + frequency
     + LM context + style + dropped-letters bonus + function-word bonus for words of <= 3 letters (kix -> ki) +
     aspirate-h bonus (gar -> ghar) + chat-skeleton bonus when the LM context supports it (bhot -> bohot, not
     bhoot)); change the word only if the best candidate's posterior clears the
     validation-tuned threshold (separate thresholds for unknown, rare in-vocabulary, truncated in-vocabulary
     (baa -> baad) and 2-letter words). An extra-dictionary word (valid_forms.extra_forms) and any word seen
     >= valid_forms.min_count times are never changed into another valid form of themselves (mehnga -> mehngay,
     aitbar -> aitbaar; rerank.other_form). Candidates come from the vocabulary plus, if configured, the extra correction
     dictionary (English list + synthetic-chat words, dictionary.py), at most `max_cands` of them. Truncations whose
     restored letters are all vowels (krna -> karna, chcha -> chacha) get their own threshold tau_abbrev_weak when
     the LM context does not clearly support the correction.
  6. unknown words only, after step 5 (loanword.py):
     a. long vowel: a frequent vocab word that is the word with one vowel lengthened wins (bazar -> bazaar, not nazar)
     b. loanword: an English word with the same consonant skeleton within 2 normalised edits (skul -> school) replaces
        the step-5 result if step 5 kept the word or chose a rare, farther word; never for real English words
Unknown words default to keep because the identity candidate competes in the posterior.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.data.vocab import load_variants, read_vocab
from src.engine import rerank
from src.engine.codemix import CodeMix
from src.engine.loanword import Loanwords, long_vowel
from src.engine.rerank import Features, Weights
from src.engine.style import StyleProfile
from src.engine.suggest import Suggester
from src.models.char_scorer import load_scorer
from src.models.edit_corrector import SymSpell
from src.models.lm import NeuralLM
from src.seed import get_device, load_config, resolve
from src.utils.text import Vocab

MAX_CANDS = 15
ASPIRATED = set("bcdgjkpt")   # consonants Roman Urdu writes with a following h (bh, ch, dh, gh, jh, kh, ph, th)


def restores_aspirate(word: str, cand: str) -> bool:
    """True if `cand` is `word` with one 'h' inserted right after an aspirable consonant (gar -> ghar)."""
    return len(cand) == len(word) + 1 and any(
        cand[i] == "h" and cand[i - 1] in ASPIRATED and cand[:i] + cand[i + 1:] == word for i in range(1, len(cand)))


@dataclass
class Flags:
    use_variants: bool = True
    use_style: bool = True
    use_codemix: bool = True
    use_context: bool = True
    use_loanwords: bool = True
    use_long_vowels: bool = True


@dataclass
class Decision:
    original: str
    output: str
    confidence: float
    reason: str


class MissingArtifactError(RuntimeError):
    pass


class Engine:
    def __init__(self, vocab_rows: list[tuple[str, int]], vocab: Vocab, lm: NeuralLM, scorer, english: set[str],
                 trusted_variants: dict[str, str], all_variants: dict[str, str], weights: Weights,
                 ngram=None, ngram_alpha: float = 0.0, max_ed: int = 2, min_len: int = 3, unk_ctx_logp: float = -14.0,
                 flags: Flags | None = None, context_pairs: dict[str, str] | None = None,
                 english_known: set[str] | None = None, long_vowel_min_len: int = 5,
                 function_word_min_count: int = 100000, alpha_by_bucket: dict[str, float] | None = None,
                 suggest_cache: dict | None = None):
        """`english_known`: large English lexicon guarding the loanword rule; without it the rule is off.
        `alpha_by_bucket` / `suggest_cache`: per-context N-gram blend weights and recent-words cache (see suggest.py)."""
        self.vocab, self.lm, self.scorer = vocab, lm, scorer
        self.loanwords = Loanwords(english, english_known) if english_known else None
        self.long_vowel_min_len = long_vowel_min_len
        self.pairs = {w: t for w, t in (context_pairs or {}).items() if w in vocab.stoi and t in vocab.stoi}
        self.sym = SymSpell(vocab_rows, max_ed)
        self._vocab_rows = vocab_rows
        self.freq = self.sym.freq
        self.total = float(sum(n for _, n in vocab_rows))
        self.codemix = CodeMix(english)
        self.trusted, self.groups = trusted_variants, all_variants
        self.w, self.min_len, self.unk_ctx = weights, min_len, unk_ctx_logp
        self.flags = flags or Flags()
        self.suggester = Suggester(lm, ngram, ngram_alpha, all_variants, alpha_by_bucket, suggest_cache)
        self.abbrev = self._abbreviation_ratios()
        self.function_words = {w for w, n in self.freq.items() if len(w) == 2 and n >= function_word_min_count}
        self.extra: set[str] = set()      # extra correction-dictionary words (configure_dictionary)
        self.extra_ctx = unk_ctx_logp      # context score for them (the LM cannot score words outside its vocabulary)
        self.max_cands = MAX_CANDS
        self.short_forms: dict[str, list[str]] = {}
        self.short_next = None             # RightContext (short_forms.py); None = previous words only
        self.short_beta, self.short_mu, self.short_mu2 = 0.0, 100.0, 0.0
        self.short_spellings: dict[str, list[str]] = {}   # krna -> [karna]; set_short_spellings
        self.short_ratio = 0.0                             # > 0: also suggest expansions of kept rarer skeletons
        self.protected_extra: set[str] = set()             # extra-dictionary words kept when typed exactly
        self.valid_form_min = 0                            # > 0: never change such a word into another form of it
        self.extra_forms = False                           # never change an extra word into another form of it

    def configure_dictionary(self, extra: dict[str, int] | None = None, extra_ctx: float | None = None,
                             max_cands: int | None = None) -> None:
        """Rebuild the candidate index from the vocabulary plus `extra` (word -> pseudo-count; see dictionary.py)."""
        extra = {w: n for w, n in (extra or {}).items() if w not in self.vocab.stoi}
        self.sym = SymSpell(self._vocab_rows + sorted(extra.items()), self.sym.max_ed)
        self.freq = self.sym.freq
        self.extra = set(extra)
        self.extra_ctx = self.unk_ctx if extra_ctx is None else extra_ctx
        self.max_cands = max_cands or MAX_CANDS
        self.abbrev = self._abbreviation_ratios()

    def set_short_spellings(self, min_count: int = 0, ratio: float = 20.0, min_len: int = 3) -> None:
        """Chat skeleton spellings: vocabulary words of >= min_len letters seen >= min_count times whose vowel-filled
        expansions (rerank.splits_clusters) are vocabulary words >= ratio times as frequent. min_count 0 = off."""
        self.short_spellings = {}
        self.short_ratio = ratio if min_count > 0 else 0.0
        if min_count <= 0:
            return
        for w, n in self.freq.items():
            if len(w) < min_len or n < min_count or w not in self.vocab.stoi or self.codemix.is_english(w):
                continue
            ex = sorted((c for c in self.sym.index.get(w, ()) if c in self.vocab.stoi and self.freq[c] >= ratio * n
                         and rerank.splits_clusters(w, c)), key=lambda c: -self.freq[c])
            if ex:
                self.short_spellings[w] = ex[:3]

    def _abbreviation_ratios(self) -> dict[str, float]:
        """word -> max freq(longer)/freq(word) over vocab words that contain `word` as a subsequence with 1-2 extra
        letters. The SymSpell deletion index already maps each word to every vocab word it is a deletion of."""
        out = {}
        for w, n in self.freq.items():
            c = self.top_expansion(w)
            if c is not None and self.freq[c] > n:
                out[w] = self.freq[c] / n
        return out

    def top_expansion(self, word: str) -> str | None:
        """Most frequent vocab word that is `word` plus 1-2 inserted letters (bht -> bohat), or None."""
        return max((c for c in self.sym.index.get(word, ()) if len(c) > len(word)), key=self.freq.__getitem__,
                   default=None)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: dict | None = None, flags: Flags | None = None, with_ngram: bool = False) -> "Engine":
        cfg = cfg or load_config()
        P = cfg["paths"]
        vdir, models, ck = resolve(P["vocab_dir"]), resolve(P["models_dir"]), resolve(P["checkpoints_dir"])
        lm_path = models / "lm.pt"
        sc_path = models / "char_scorer.pt"
        for p in (vdir / "vocab.tsv", lm_path, sc_path):
            if not p.exists():
                raise MissingArtifactError(f"missing artifact: {p}. Run scripts/train_all.py first.")
        rows = read_vocab(vdir / "vocab.tsv")
        vocab = Vocab([w for w, _ in rows], [n for _, n in rows])
        dev = torch.device("cpu")
        lm = NeuralLM(lm_path, vocab, dev)
        scorer = load_scorer(sc_path, dev)
        def word_set(name: str) -> set[str]:
            p = vdir / name
            return {l.strip() for l in open(p, encoding="utf-8") if l.strip()} if p.exists() else set()
        english, english_known = word_set("english_common.txt"), word_set("english_known.txt")
        weights = Weights()
        wj = models / "engine_config.json"
        alpha, by_bucket, cache = 0.0, {}, None
        if wj.exists():
            d = json.loads(wj.read_text())
            weights = Weights.from_dict(d["weights"])
            alpha = d.get("ngram_alpha", 0.0)
            by_bucket = d.get("ngram_alpha_by_bucket", {})
            cache = d.get("suggest_cache")
        ng = None
        if with_ngram and (models / "ngram.pkl").exists() and (alpha > 0 or any(a > 0 for a in by_bucket.values())):
            from src.models.ngram import NGramModel
            ng = NGramModel.load(models / "ngram.pkl")
        trusted = load_variants(vdir / "variants.tsv", trusted_only=True)
        allv = load_variants(vdir / "variants.tsv", trusted_only=False)
        eng = cls(rows, vocab, lm, scorer, english, trusted, allv, weights, ng, alpha,
                   cfg["engine"]["max_edit_distance"], flags=flags,
                   context_pairs=cfg["engine"].get("context_pairs"), english_known=english_known,
                   long_vowel_min_len=cfg["engine"].get("long_vowel_min_len", 5),
                   function_word_min_count=cfg["engine"].get("function_word_min_count", 100000),
                   alpha_by_bucket=by_bucket if ng is not None else None, suggest_cache=cache)
        conf = json.loads(wj.read_text()) if wj.exists() else {}
        spec = conf.get("dictionary")
        # chat words come from this file (a frozen copy keeps a deployed engine fixed when the chat set grows)
        chat_file = resolve(P.get("synthetic_dir", "data/synthetic")) / ((spec or {}).get("chat_file") or "chat_train.txt")
        from src.engine.dictionary import load_extra_words
        if spec or conf.get("max_cands"):
            extra = load_extra_words(spec, vdir, chat_file, set(vocab.stoi))
            eng.configure_dictionary(extra, (spec or {}).get("ctx"), conf.get("max_cands"))
        vf = conf.get("valid_forms") or {}
        eng.valid_form_min = int(vf.get("min_count", 0))
        eng.extra_forms = bool(vf.get("extra_forms", False))
        mode = vf.get("protect_extra") or "none"
        if mode in ("chat", "all") and eng.extra:
            eng.protected_extra = set(eng.extra) if mode == "all" else eng.extra & set(load_extra_words(
                {"sources": ["chat"], "min_len": 1}, vdir, chat_file, set(vocab.stoi)))
        ss = conf.get("short_spelling") or {}
        if ss.get("min_count", 0) > 0:
            eng.set_short_spellings(int(ss["min_count"]), float(ss.get("ratio", 20.0)), int(ss.get("min_len", 3)))
        eng.short_forms = {k: [w for w in v if w in eng.freq]
                           for k, v in (cfg["engine"].get("short_form_options") or {}).items()}
        sf = conf.get("short_form") or {}
        if eng.short_forms and sf.get("beta", 0) > 0:
            from src.engine.short_forms import FILE_NAME, RightContext
            eng.short_next = RightContext.load(vdir / sf.get("file", FILE_NAME))   # counts file named per config
            eng.short_beta, eng.short_mu = float(sf["beta"]), float(sf.get("mu", 100.0))
            eng.short_mu2 = float(sf.get("mu2", 0.0))
        return eng

    # ------------------------------------------------------------------ features
    def features(self, word: str, prev: list[str], style: StyleProfile | None = None) -> Features:
        ed = 1 if len(word) < self.min_len else self.sym.max_ed   # distance 2 from a 2-letter word is almost anything
        top = self.sym.candidates(word, ed)[:self.max_cands]
        cands, dists = [word] + [c for c, _, _ in top], [d for _, d, _ in top]
        char = self.scorer.score(word, cands).numpy().astype(np.float64)
        ins = np.array([0.0] + [1.0 if len(c) > len(word) and rerank.is_subsequence(word, c) else 0.0
                                for c in cands[1:]])
        floor = math.log(0.5 / self.total)
        freq = np.array([math.log(self.freq[c] / self.total) if c in self.freq else floor for c in cands])
        ctx = np.zeros(len(cands))
        if self.flags.use_context:
            lp = self.lm.log_probs(prev)
            for i, c in enumerate(cands):
                j = self.vocab.stoi.get(c)
                ctx[i] = float(lp[j]) if j is not None else (self.extra_ctx if c in self.extra else self.unk_ctx)
        pref = None
        if style is not None and self.flags.use_style:
            pref = np.array([1.0 if style.is_preferred(c) else 0.0 for c in cands])
        fw_ok = len(word) <= 3 and word not in self.codemix.english   # never pull English words (top, bed) to ki/ke
        fw = np.array([0.0] + [1.0 if fw_ok and c in self.function_words else 0.0 for c in cands[1:]])
        asp = np.array([0.0] + [1.0 if restores_aspirate(word, c) else 0.0 for c in cands[1:]])
        is_extra = np.array([c in self.extra for c in cands]) if self.extra else None
        skel = np.array([0.0] + [1.0 if rerank.splits_clusters(word, c) else 0.0 for c in cands[1:]])
        return Features(cands, char, freq, ctx, pref, ins, fw, asp, self.extra_features(word, cands, dists), is_extra,
                        skel)

    def extra_features(self, word: str, cands: list[str], dists: list[int]) -> np.ndarray:
        """v5 columns in rerank.EXTRA order; row 0 (identity) carries only the identity biases."""
        x = np.zeros((len(cands), len(rerank.EXTRA)))
        for i, (c, d) in enumerate(zip(cands[1:], dists), start=1):
            x[i, 0], x[i, 1], x[i, 2] = d == 1, d == 2, len(c) - len(word)
        known = word in self.freq
        x[0, 3], x[0, 4], x[0, 5] = known, not known, self.is_short(word)
        return x

    # ------------------------------------------------------------------ decisions
    def is_short(self, word: str) -> bool:
        return len(word) < self.min_len

    def frequent_kept(self, word: str, w: Weights | None = None) -> bool:
        """Step 4: frequent in-vocabulary word that is not an abbreviation of a much more frequent word."""
        w = w or self.w
        if word not in self.freq or self.freq[word] < w.rare_count:
            return False
        return not self.is_abbrev(word, w)

    def is_abbrev(self, word: str, w: Weights | None = None) -> bool:
        """In-vocabulary word that is a truncation of a word >= abbrev_ratio times more frequent (krna, baa)."""
        w = w or self.w
        return w.abbrev_ratio > 0 and self.abbrev.get(word, 0.0) >= w.abbrev_ratio

    def truncated(self, word: str, w: Weights | None = None) -> bool:
        """Rare in-vocabulary word eligible for the truncation threshold tau_abbrev (baa -> baad); English words
        (hot, add) keep the ordinary rare-word threshold."""
        return word in self.freq and self.is_abbrev(word, w) and word not in self.codemix.english

    def needs_candidates(self, word: str, prev: list[str] | None = None) -> tuple[bool, str]:
        """Steps 1-4 of the decision flow. Returns (consider_correcting, reason_if_kept)."""
        if len(word) < 2 or not word.isalpha() or (self.is_short(word) and self.w.tau_short > 1):
            return False, "short_or_nonalpha"
        if self.flags.use_codemix and self.codemix.is_english(word, prev[-1] if prev else None):
            return False, "english"
        if self.flags.use_variants and word in self.trusted:
            return False, "approved_variant"
        if word in self.short_spellings:
            return False, "short_spelling"
        if word in self.protected_extra:
            return False, "dictionary_word"
        if self.frequent_kept(word):
            return False, "known"
        return True, ""

    def pair_margin(self, word: str, prev: list[str]) -> float | None:
        """LM log-prob margin of the configured context-pair target over `word`, or None if `word` is not a pair."""
        if word not in self.pairs or not self.flags.use_context:
            return None
        lp = self.lm.log_probs(prev)
        return float(lp[self.vocab.stoi[self.pairs[word]]] - lp[self.vocab.stoi[word]])

    def decide(self, word: str, prev: list[str], style: StyleProfile | None = None) -> Decision:
        go, why = self.needs_candidates(word, prev)
        if (go or why == "known") and self.w.pair_margin > 0 and word in self.pairs \
                and not (style is not None and self.flags.use_style and style.is_preferred(word)):
            m = self.pair_margin(word, prev)
            if m is not None and m >= self.w.pair_margin:
                return Decision(word, self.pairs[word], 1 / (1 + math.exp(-m)), "context_pair")
        if not go:
            return Decision(word, word, 1.0, why)
        known = word in self.freq
        f = self.features(word, prev, style)
        out, conf = rerank.choose(f, self.w, known, self.flags.use_context, self.flags.use_style,
                                  short=self.is_short(word), abbrev=self.truncated(word))
        if out != word and self.guards_form(word, out):
            return Decision(word, word, 1.0 - conf, "valid_form_kept")
        if not known:
            rule = self.unknown_word_rule(word, out)
            if rule is not None:
                return rule
        return Decision(word, out, conf, "corrected" if out != word else ("rare_known_kept" if known else "unknown_kept"))

    def guards_form(self, word: str, out: str) -> bool:
        """True if `out` is only another valid form of `word` and `word` is an extra-dictionary word (extra_forms)
        or common enough (>= valid_form_min)."""
        if out not in self.freq or not rerank.other_form(word, out):
            return False
        return (self.extra_forms and word in self.extra) or \
            (self.valid_form_min > 0 and self.freq.get(word, 0) >= self.valid_form_min)

    def unknown_word_rule(self, word: str, base: str, w: Weights | None = None) -> Decision | None:
        """Step 6: long-vowel spelling or English loanword for an unknown word, given the reranker's choice `base`."""
        w = w or self.w
        if self.flags.use_long_vowels and len(word) >= self.long_vowel_min_len:
            v = long_vowel(word, self.freq, w.rare_count)
            if v is not None and v != base:
                return Decision(word, v, 0.9, "long_vowel")
        if self.flags.use_loanwords and self.loanwords is not None:
            t = self.loanwords.target(word)
            if t is not None and t[0] != base and \
                    self.loanwords.beats(word, t[0], t[1], base, self.freq.get(base, 0), w.rare_count):
                return Decision(word, t[0], 0.9, "loanword")
        return None

    def correct(self, text: str, user_style: dict[str, str] | None = None) -> dict:
        style = StyleProfile(user_style, self.groups) if (user_style is not None and self.flags.use_style) else None
        words = text.split()
        out, changes, suggestions = [], [], []
        for i, w in enumerate(words):
            lw = w.lower()
            d = self.decide(lw, out[-4:], style)
            out.append(d.output if d.output != lw else w)
            if d.output != lw:
                changes.append({"original": w, "suggested": d.output, "confidence": round(d.confidence, 4)})
            elif d.reason == "short_spelling":
                opts = self.rank_readings(self.short_spellings[lw], [x.lower() for x in out[-5:-1]])
                suggestions.append({"index": i, "original": w, "options": opts})
            elif self.short_ratio > 0 and d.reason in ("rare_known_kept", "unknown_kept") and \
                    (ex := self.skeleton_expansions(lw)):
                opts = self.rank_readings(ex, [x.lower() for x in out[-5:-1]])
                suggestions.append({"index": i, "original": w, "options": opts})
            elif lw in self.short_forms:
                nxt = [x.lower() for x in words[i + 1:i + 3]]
                opts = self.short_form_suggestions(lw, [x.lower() for x in out[-5:-1]], *nxt)
                if opts:
                    suggestions.append({"index": i, "original": w, "options": opts})
            if style is not None:
                style.observe([lw])
        return {"original": text, "corrected": " ".join(out), "changes": changes, "suggestions": suggestions}

    def skeleton_expansions(self, word: str) -> list[str]:
        """Vocabulary words that fill `word`'s consonant clusters with vowels and are >= short_ratio times as frequent
        (bht -> bohat), most frequent first; at most 3."""
        if len(word) < 3 or not word.isalpha():
            return []
        n = max(1, self.freq.get(word, 0))
        return sorted((c for c in self.sym.index.get(word, ()) if c in self.vocab.stoi
                       and self.freq[c] >= self.short_ratio * n and rerank.splits_clusters(word, c)),
                      key=lambda c: -self.freq[c])[:3]

    def rank_readings(self, opts: list[str], prev: list[str]) -> list[dict]:
        """`opts` ranked by the LM given the previous words, with probabilities renormalised over them."""
        lp = self.lm.log_probs(prev) if self.flags.use_context else None
        s = np.array([float(lp[self.vocab.stoi[o]]) if lp is not None and o in self.vocab.stoi
                      else math.log(self.freq.get(o, 1)) for o in opts])
        p = np.exp(s - s.max())
        p /= p.sum()
        return [{"word": o, "probability": round(float(q), 4)} for q, o in sorted(zip(p, opts), key=lambda t: -t[0])]

    def short_form_suggestions(self, word: str, prev: list[str], next_word: str | None = None,
                               next2: str | None = None) -> list[dict]:
        """Readings of an ambiguous short form (k -> ki / ke / ka), most likely first given the previous words and,
        if known, the next one or two words (short_forms.py; a missing second word = end of the text).
        `probability` is the combined score renormalised over the readings. Never applied automatically."""
        opts = self.short_forms.get(word, [])
        if not opts:
            return []
        if self.flags.use_context:
            lp = self.lm.log_probs(prev)
            s = np.array([float(lp[self.vocab.stoi[o]]) if o in self.vocab.stoi else self.unk_ctx for o in opts])
        else:
            s = np.array([math.log(self.freq.get(o, 1)) for o in opts])
        if next_word and self.short_next is not None and self.short_beta > 0:
            from src.engine.short_forms import END
            r = self.short_next.log_ratio(opts, next_word, next2 or END, self.short_mu, self.short_mu2)
            if r is not None:
                s = s + self.short_beta * np.array(r)
        p = np.exp(s - s.max())
        p /= p.sum()
        return [{"word": o, "probability": round(float(q), 4)} for q, o in sorted(zip(p, opts), key=lambda t: -t[0])]

    def correct_word(self, word: str, prev: list[str], style: StyleProfile | None = None) -> str:
        return self.decide(word, prev, style).output

    def suggest(self, context: str, prefix: str = "", top_k: int = 3, user_style: dict[str, str] | None = None):
        style = StyleProfile(user_style, self.groups) if (user_style is not None and self.flags.use_style) else None
        return self.suggester.suggest(context.lower().split(), prefix.lower(), top_k, style)
