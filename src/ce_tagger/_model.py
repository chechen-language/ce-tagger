"""The local model: lexical evidence, two logistic regressions and a subtitle classifier. Standard library only.

Per word token:
  1. lexical evidence: word-unigram + character 5-gram language models, Chechen vs Russian; counts; whether the
     dictionaries attest the word (2 = listed, also in old/new spelling; 1 = a form of a listed word; 0 = no);
     whether the word starts with a Russian word (RB) or is a Russian adjective minus its ending (RA); for an
     unattested word also whether it begins or ends with a listed form (CB, CS) and its letters
  2. stage 1: logistic regression over these values for the token and its neighbours
  3. stage 2: the same plus the stage-1 probabilities of the neighbours
  4. subtitle ("ru" or "other"): a third logistic regression over the letters of the word
The feature functions below are the ones the model was trained with; changing them needs a retraining.
"""

import math
import re
import zlib
from collections import Counter, defaultdict

BOS, EOS = "^", "$"
CYR = re.compile(r"^[а-яёӏ]+(?:-[а-яёӏ]+)*$")
TOK = re.compile(r"[\w\-]+")
STRONG = re.compile(r"[.!?…«»\"„“”()\[\]\n:;–—]|\s-\s")
MARKERS = ("ӏ", "кх", "къ", "хь", "аь", "оь", "уь", "юь", "яь", "гӏ", "еь")
HASH_BITS = 20
MASK = (1 << HASH_BITS) - 1
CE_EDGES = (1, 2, 5, 20, 100)
RU_EDGES = (1, 5, 50, 500, 5000)
MIN_BASE = 3
CLITICS = frozenset({"м", "кх", "те", "а", "ткъа", "й", "хӏун", "хьа", "ма", "ца"})


def fhash(s):
    return zlib.crc32(s.encode("utf-8")) & MASK


def loose(w):
    """Old and new spelling made equal (йа = я, йу = ю, йе = е, ё = е)."""
    return w.replace("йа", "я").replace("йу", "ю").replace("йе", "е").replace("ё", "е")


class CharLM:
    """Character n-gram model over word types, interpolated Witten-Bell."""

    def __init__(self, order=5):
        self.n = order
        self.counts = defaultdict(Counter)
        self._cache = {}

    def fit(self, types):
        vocab = set()
        for w in types:
            s = BOS * (self.n - 1) + w + EOS
            for i in range(self.n - 1, len(s)):
                ch = s[i]
                vocab.add(ch)
                for k in range(0, self.n):
                    self.counts[s[i - k:i]][ch] += 1.0
        self.V = len(vocab) + 1
        return self._finish()

    def _finish(self):
        self.tot = {c: sum(v.values()) for c, v in self.counts.items()}
        self.types = {c: sum(1 for x in v.values() if x > 1e-9) for c, v in self.counts.items()}
        self._cache = {}
        return self

    def _p(self, ctx, ch):
        p = 1.0 / self.V
        for k in range(0, len(ctx) + 1):
            c = ctx[len(ctx) - k:] if k else ""
            cnt = self.counts.get(c)
            if cnt is None or self.tot[c] <= 1e-9:
                break
            types, total = self.types[c], self.tot[c]
            lam = total / (total + types)
            p = lam * max(cnt.get(ch, 0.0), 0.0) / total + (1 - lam) * p
        return p

    def logprob(self, w):
        r = self._cache.get(w)
        if r is None:
            s = BOS * (self.n - 1) + w + EOS
            r = sum(math.log(max(self._p(s[i - self.n + 1:i], s[i]), 1e-300)) for i in range(self.n - 1, len(s)))
            self._cache[w] = r
        return r

    def dump(self):
        return {"n": self.n, "V": self.V, "counts": {c: dict(v) for c, v in self.counts.items()}}

    @classmethod
    def from_dump(cls, d):
        m = cls(d["n"])
        m.V = d["V"]
        m.counts = d["counts"]
        return m._finish()


class DictLookup:
    """Do the dictionaries attest the word?

    A form of a listed word is recognised by cutting the word into stem + ending and trying the endings that go
    together with this ending in at least 20 paradigms of the orthographic dictionary.
    """

    def __init__(self, lemma, par, other, pairs, pairs_hw, returned=()):
        self.lemma = {w for w in lemma if "-" not in w}  # headwords and Chechen equivalents
        self.par = {w for w in par if "-" not in w}  # listed paradigm forms
        self.exact = set(lemma) | set(par) | set(other)
        self.loose = {loose(w) for w in self.exact}
        self.returned = set(returned)  # forms whose initial form a large model named
        self.by_e = defaultdict(set)  # ending of the text form -> endings of listed forms
        self.by_e_hw = defaultdict(set)
        for a, b in pairs:
            if a:
                self.by_e[b].add(a)
        for a, b in pairs_hw:
            self.by_e_hw[b].add(a)
        self._memo = {}

    def stem_hit(self, w):
        for n in range(len(w), MIN_BASE - 1, -1):
            if len(w) - n > 10:
                break
            stem, e = w[:n], w[n:]
            for e0 in self.by_e_hw.get(e, ()):
                if len(e0) <= 10 and stem + e0 in self.lemma:
                    return True
            if e:
                for e0 in self.by_e.get(e, ()):
                    if len(e0) <= 10 and stem + e0 in self.par:
                        return True
        return False

    def level(self, w, allow_hyph=True, use_returned=True):
        """2 = listed (exact or old/new spelling), 1 = form of a listed word, 0 = not attested.

        ``use_returned=False`` leaves out the forms that entered the data through the initial-form check, so the
        answer is the one the dictionaries alone give."""
        key = (w, allow_hyph, use_returned)
        r = self._memo.get(key)
        if r is None:
            r = self._memo[key] = self._level(w, allow_hyph, use_returned)
        return r

    def _level(self, w, allow_hyph, use_returned):
        if w in self.exact:
            return 2
        lw = loose(w)
        if lw in self.loose:
            return 2
        if self.stem_hit(w) or (lw != w and self.stem_hit(lw)):
            return 1
        if allow_hyph and "-" in w:
            parts = w.split("-")
            ok = [(i > 0 and q in CLITICS) or self.level(q, False, use_returned) > 0 for i, q in enumerate(parts)]
            if all(ok) and any(not (i > 0 and q in CLITICS) for i, q in enumerate(parts)):
                return 1
        if use_returned and w in self.returned:
            return 1
        return 0


def ru_base(w, ru_counts):
    """-> (RB, RA). RB: the longest beginning of the word (4+ letters) that is itself a frequent Russian word,
    as "<its length, capped at 7>.<letters left, capped at 4>" or "0". RA: the word ends in -и and becomes a
    Russian adjective when the ending is restored (аккуратни -> аккуратный, аргунски -> аргунский)."""
    rb = "0"
    for n in range(len(w), 3, -1):
        if ru_counts.get(w[:n], 0) >= 20:
            rb = f"{min(n, 7)}.{min(len(w) - n, 4)}"
            break
    ra = 0
    if len(w) >= 5 and w.endswith("и"):
        if ru_counts.get(w + "й", 0) >= 5 or ru_counts.get(w[:-1] + "ый", 0) >= 5 or ru_counts.get(w[:-1] + "ой", 0) >= 5:
            ra = 1
    return rb, ra


def dict_affix(w, exact):
    """-> (CB, CS) for a word the dictionaries do not attest. CB: its longest beginning (3+ letters, not the whole
    word) that is a listed form, as "<length, capped at 7>.<letters left, capped at 4>" or "0". CS: its longest
    ending (4+ letters) that is a listed form, same notation (a preverb + a listed form: тӏе + етталуш)."""
    cb = cs = "0"
    for n in range(len(w) - 1, 2, -1):
        if w[:n] in exact:
            cb = f"{min(n, 7)}.{min(len(w) - n, 4)}"
            break
    for n in range(1, len(w) - 3):
        if w[n:] in exact:
            cs = f"{min(len(w) - n, 7)}.{min(n, 4)}"
            break
    return cb, cs


def bucket(c, edges):
    for i, e in enumerate(edges):
        if c < e:
            return i
    return len(edges)


def unichar_lp(c, lb, n_tokens, n_types):
    return math.log((c + n_types * math.exp(lb)) / (n_tokens + n_types))


def base_record(w, cap, lp_ce, lp_ru, c_ce, c_ru, c_rl, d_level, rb, ra, cb="0", cs="0"):
    """Lexical values of one word token. None for a non-word token."""
    if not w:
        return None
    llr = lp_ru - lp_ce
    lb = max(-7, min(7, int(math.floor(llr / 3.0))))
    return (lb, bucket(c_ce, CE_EDGES), bucket(c_ru, RU_EDGES), min(int(c_rl), 2), int(d_level),
            int(any(m in w for m in MARKERS)), int(cap), w, rb, int(ra), cb, cs)


def _lc(lb):
    return "a" if lb <= -3 else "b" if lb <= -1 else "c" if lb <= 1 else "d" if lb <= 3 else "e"


def features1(recs, cx, i, flags):
    """Stage-1 feature strings of token i. recs: base records (None = non-word token);
    cx[i] = (strong boundary before the token, punctuation class of the gap before it, inside quotes)."""
    r = recs[i]
    L, CE, RU, RL, D, M, CAP, w, RB, RA, CB, CS = r  # noqa: N806  (names of the trained features)
    n = len(recs)
    f = ["b", f"L={L}", f"CE={CE}", f"RU={RU}", f"RL={RL}", f"D={D}", f"M={M}", f"CAP={CAP}",
         f"L={L}|CE={CE}", f"L={L}|RU={RU}", f"CE={CE}|RU={RU}|D={D}", f"L={L}|D={D}", f"RL={RL}|CE={CE}",
         "s1=" + w[-1:], "s2=" + w[-2:], "s3=" + w[-3:], f"len={min(len(w), 12)}",
         f"bb={cx[i][0]}", f"ba={cx[i + 1][0] if i + 1 < n else 1}"]
    f += [f"D={D}|CE={CE}|RL={RL}", f"D={D}|RU={RU}", f"D={D}|M={M}", f"D={D}|L={L}|CE={CE}"]
    if flags["rb"]:
        f += [f"RB={RB}", f"RB={RB}|D={D}", f"RB={RB}|CE={CE}", f"RB={RB}|M={M}", f"RA={RA}|D={D}", f"RA={RA}|CE={CE}"]
    if D == 0:  # a word no dictionary attests is judged by what it is made of
        if flags["aff"]:
            f += [f"CB={CB}", f"CS={CS}", f"CB={CB}|CS={CS}", f"CB={CB}|RB={RB}", f"CS={CS}|RB={RB}", f"CB={CB}|CE={CE}",
                  f"CB={CB}|M={M}", f"CS={CS}|M={M}"]
        if flags["ng"]:
            s = "^" + w + "$"
            for k in (1, 2, 3):
                f += [f"n{k}:" + s[j:j + k] for j in range(len(s) - k + 1)]
            f += ["n4:" + s[:4], "n4:" + s[-4:], "n5:" + s[-5:]]
    gb, ga, inq = cx[i][1], (cx[i + 1][1] if i + 1 < n else "END"), cx[i][2]
    f += [f"gb={gb}", f"ga={ga}", f"gb={gb}|ga={ga}", f"inq={inq}", f"CAP={CAP}|bb={cx[i][0]}", f"CAP={CAP}|inq={inq}",
          f"inq={inq}|L={L}", f"gb={gb}|CAP={CAP}"]
    lc = {}
    for k in (-2, -1, 1, 2):
        j = i + k
        if j < 0 or j >= n:
            f.append(f"{k}:PAD")
            lc[k] = "P"
            continue
        q = recs[j]
        if q is None:
            f.append(f"{k}:NW")
            lc[k] = "N"
            continue
        lc[k] = _lc(q[0])
        f += [f"{k}:L={q[0]}", f"{k}:CE={q[1]}", f"{k}:RU={q[2]}", f"{k}:D={q[4]}", f"{k}:RL={q[3]}"]
        if abs(k) == 1:
            strong = cx[i][0] if k == -1 else cx[j][0]
            f.append(f"{k}:L={lc[k]}|s={strong}")
    c0 = _lc(L)
    f += [f"c0={c0}|c-1={lc[-1]}", f"c0={c0}|c+1={lc[1]}", f"c-1={lc[-1]}|c+1={lc[1]}",
          f"c0={c0}|c-1={lc[-1]}|c+1={lc[1]}"]
    S = C = 0  # noqa: N806
    for j in range(max(0, i - 4), min(n, i + 5)):
        q = recs[j]
        if j != i and q is not None:
            S += q[0] >= 1  # noqa: N806
            C += q[0] <= -2  # noqa: N806
    S, C = min(S, 4), min(C, 6)  # noqa: N806
    f += [f"WS={S}", f"WC={C}", f"c0={c0}|WS={S}", f"c0={c0}|WC={C}", f"WS={S}|WC={C}", f"c0={c0}|inq={inq}|WS={S}",
          f"c0={c0}|gb={gb}", f"c0={c0}|ga={ga}"]
    if RU >= 4 and CE >= 3:
        f += ["hg=" + w, f"hg={w}|c-1={lc[-1]}", f"hg={w}|c+1={lc[1]}", f"hg={w}|WS={S}"]
    return f


def _pb(p):
    return max(-12, min(12, int(round(2 * math.log(max(p, 1e-6) / max(1 - p, 1e-6))))))


def features2(recs, cx, P, i, flags):  # noqa: N803
    """Stage-2 feature strings: everything of stage 1 plus the stage-1 probabilities of the token and its neighbours
    (lets a short homograph such as "и" or "а" follow the Russian or Chechen words around it)."""
    n = len(recs)
    r = recs[i]
    p0 = _pb(P[i])
    f = features1(recs, cx, i, flags)
    f += [f"2:P={p0}", f"2:P={p0}|D={r[4]}", f"2:P={p0}|CE={r[1]}", f"2:P={p0}|RU={r[2]}", f"2:P={p0 // 3}|inq={cx[i][2]}"]
    nb = {}
    for k in (-3, -2, -1, 1, 2, 3):
        j = i + k
        if j < 0 or j >= n:
            nb[k] = "PAD"
        elif recs[j] is None:
            nb[k] = "NW"
        else:
            nb[k] = _pb(P[j]) // 3
        f.append(f"2:{k}:P={nb[k]}")
    c0 = p0 // 3
    f += [f"2:P={c0}|-1:P={nb[-1]}", f"2:P={c0}|1:P={nb[1]}", f"2:-1:P={nb[-1]}|1:P={nb[1]}",
          f"2:P={c0}|-1:P={nb[-1]}|1:P={nb[1]}", f"2:-2:P={nb[-2]}|-1:P={nb[-1]}", f"2:1:P={nb[1]}|2:P={nb[2]}"]
    hi = lo = 0
    for j in range(max(0, i - 5), min(n, i + 6)):
        if j != i and recs[j] is not None:
            hi += P[j] > 0.5
            lo += P[j] < 0.1
    hi, lo = min(hi, 6), min(lo, 8)
    f += [f"2:hi={hi}", f"2:lo={lo}", f"2:P={c0}|hi={hi}", f"2:hi={hi}|lo={lo}"]
    if r[2] >= 4 and r[1] >= 3:
        f += [f"2:hg={r[7]}|-1:P={nb[-1]}", f"2:hg={r[7]}|1:P={nb[1]}", f"2:hg={r[7]}|hi={hi}"]
    return f


def features_sub(r):
    """Subtitle of a marked token ("other" against "ru"): the letters of the word and how Russian it looks."""
    w = r[7]
    s = "^" + w + "$"
    f = ["b", f"L={r[0]}", f"RU={r[2]}", f"M={r[5]}", f"RB={r[8]}", f"len={min(len(w), 12)}", f"RU={r[2]}|M={r[5]}"]
    for k in (1, 2, 3, 4):
        f += [f"g{k}:" + s[j:j + k] for j in range(len(s) - k + 1)]
    return f


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0


def gap_class(g):
    c = ""
    if any(ch in g for ch in "«»\"„“”"):
        c += "q"
    if "!" in g or "?" in g:
        c += "e"
    if "." in g or "…" in g:
        c += "s"
    if "\n" in g:
        c += "n"
    if "–" in g or "—" in g or " - " in g:
        c += "d"
    if ":" in g or ";" in g:
        c += "c"
    if any(ch in g for ch in "()[]"):
        c += "p"
    if "," in g:
        c += "k"
    return c or "_"


def tokenize(text, normalize):
    """-> list of (start, end, word or '', strong_boundary_before, capitalised, gap_class_before, inside_quotes)."""
    out, prev = [], 0
    stack = []  # open quotes of the current paragraph
    for m in TOK.finditer(text):
        gap = text[prev:m.start()]
        for ch in gap:
            if ch == "\n":
                stack = []
            elif ch in "«„":
                stack.append(ch)
            elif ch == "»" or ch == "”":
                if stack:
                    stack.pop()
            elif ch == "“":
                if stack and stack[-1] == "„":
                    stack.pop()
                else:
                    stack.append(ch)
            elif ch == '"':
                if stack and stack[-1] == '"':
                    stack.pop()
                else:
                    stack.append(ch)
        w = normalize(m.group()) or ""
        if not CYR.match(w):
            w = ""
        b = 1 if (not out or STRONG.search(gap)) else 0
        out.append((m.start(), m.end(), w, b, int(text[m.start()].isupper()), gap_class(gap) if out else "START",
                    int(bool(stack))))
        prev = m.end()
    return out


class Scorer:
    """The saved model: lexicons, character models, dictionary data and weights."""

    def __init__(self, model):
        self.meta = {k: model[k] for k in ("name", "version", "created", "rule", "trained_on") if k in model}
        self.ce, self.ru, self.rl = model["ce"], model["ru"], model["rl"]
        self.char_ce = CharLM.from_dump(model["char_ce"])
        self.char_ru = CharLM.from_dump(model["char_ru"])
        dc = model["dict"]
        self.dict = DictLookup(dc["lemma"], dc["par"], dc["other"], dc["pairs"], dc["pairs_hw"], dc["returned"])
        self.w1 = {int(k): v for k, v in model["w1"].items()}
        self.w2 = {int(k): v for k, v in model["w2"].items()}
        self.ws = {int(k): v for k, v in model["ws"].items()}
        self.threshold = model.get("threshold", 0.5)
        self.flags = {"rb": True, "aff": True, "ng": True, **model.get("flags", {})}
        self._lex = {}
        self._sub = {}

    def lex(self, w):
        """(log P Chechen, log P Russian, count in Chechen text, count in Russian reference, count as not Chechen,
        dictionary level, RB, RA, CB, CS)."""
        r = self._lex.get(w)
        if r is None:
            c_ce = self.ce["counts"].get(w, 0)
            c_ru = self.ru["counts"].get(w, 0)
            r = (unichar_lp(c_ce, self.char_ce.logprob(w), self.ce["N"], self.ce["T"]),
                 unichar_lp(c_ru, self.char_ru.logprob(w), self.ru["N"], self.ru["T"]),
                 c_ce, c_ru, self.rl["counts"].get(w, 0), self.dict.level(w), *ru_base(w, self.ru["counts"]),
                 *dict_affix(w, self.dict.exact))
            self._lex[w] = r
        return r

    def seen(self, w):
        """Did the word occur in the training corpus (as Chechen or as not Chechen)?"""
        return w in self.ce["counts"] or w in self.rl["counts"]

    def _score(self, weights, feats):
        return sigmoid(sum(weights.get(fhash(x), 0.0) for x in feats))

    def score(self, text, normalize):
        """-> list of (start, end, word, P(not Chechen)); word is "" and P is None for a token that is not a word."""
        toks = tokenize(text, normalize)
        recs = [base_record(t[2], t[4], *self.lex(t[2])) if t[2] else None for t in toks]
        cx = [(t[3], t[5], t[6]) for t in toks]
        n = len(toks)
        p1 = [self._score(self.w1, features1(recs, cx, i, self.flags)) if recs[i] is not None else 0.0 for i in range(n)]
        return [(t[0], t[1], t[2], self._score(self.w2, features2(recs, cx, p1, i, self.flags)) if recs[i] is not None
                 else None) for i, t in enumerate(toks)]

    def subtitle(self, w):
        """"ru" or "other" for a marked word: which kind of foreign word its letters look like."""
        r = self._sub.get(w)
        if r is None:
            rec = base_record(w, 0, *self.lex(w))
            r = self._sub[w] = "other" if self._score(self.ws, features_sub(rec)) > 0.5 else "ru"
        return r
