"""
canvas4 phonetic vocabulary: Greek phones (kairos style) + every Greek letter and punctuation mark.

Phones as in ~/projects/kairos (Υ6Φ): one unit per phone, vowels with stress (0/1), each phone in a
word-initial ("^") and a word-internal form. Graphemes: all Greek letters (lower/upper, tonos,
dialytika, final sigma), digits, punctuation and the word space. One vocabulary, three tiers:

    tier "ph"  phones           (timed: onset + duration)
    tier "gr"  letters          (timed: onset + duration, from CTC alignment)
    tier "pu"  punctuation/space (instant events at word boundaries)
    tier "mu"  music notes ♩ ♪ ♫ ♬ (Στεφ 14/12/2026; timed: onset = beat, duration = beat period, so the tempo
               reaches the mind through the duration injection and the time RoPE): ♩ ♪ ♫ then ♬ repeated

g2p(): rule-based Greek grapheme -> phoneme with, for every phone, the span of letters it came from.
MIT license.
"""
from __future__ import annotations

import re
import unicodedata

# ------------------------------------------------------------------ inventory

VOWELS = ("a", "e", "i", "o", "u")
CONSONANTS = ("p", "t", "k", "b", "d", "g", "f", "v", "th", "dh", "x", "gh", "s", "z", "m", "n", "l", "r",
              "c", "j", "xj", "ghj", "nj", "lj", "ts", "dz", "ng")
# IPA for display: c=c, j=ɟ, xj=ç, ghj=ʝ, nj=ɲ, lj=ʎ, ng=ŋ, th=θ, dh=ð, x=x, gh=ɣ
IPA = {"th": "θ", "dh": "ð", "gh": "ɣ", "c": "c", "j": "ɟ", "xj": "ç", "ghj": "ʝ", "nj": "ɲ", "lj": "ʎ", "ng": "ŋ",
       "ts": "ts", "dz": "dz"}
PHONES = tuple([v + s for v in VOWELS for s in "01"] + list(CONSONANTS))          # 10 + 27 = 37

LOWER = "αβγδεζηθικλμνξοπρστυφχψωςάέήίόύώϊϋΐΰ"
UPPER = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩΆΈΉΊΌΎΏΪΫ"
DIGITS = "0123456789"
PUNCT = (".", ",", ";", "!", "\u0387", ":", "«", "»", "\"", "'", "(", ")", "-", "–", "—", "…", " ")
SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>", "<mask>")
MUSIC = ("♩", "♪", "♫", "♬")      # appended after punctuation: ids 175-178; V 175 -> 179 (vocab_upgrade.py pads old checkpoints)
V_OLD = 175

TOKENS = list(SPECIALS) + [("^" if i else "") + p for p in PHONES for i in (1, 0)] \
    + list(LOWER) + list(UPPER) + list(DIGITS) + list(PUNCT) + list(MUSIC)
ID = {t: i for i, t in enumerate(TOKENS)}
# the άνω τελεία is the Greek one, U+0387 (shown as such); NFC folds it into the middle dot U+00B7, which maps to the same id.
# Besides punctuation it marks silence: one every 0.5 s of silence (silence.py), in the ear, the mind's inflows,
# outflows and inner state.
ANO = ID["\u0387"]
ID["\u00b7"] = ANO
V = len(TOKENS)
N_SPECIAL = len(SPECIALS)
PH0, PH1 = N_SPECIAL, N_SPECIAL + 2 * len(PHONES)                                   # phone id range
GR0, GR1 = PH1, PH1 + len(LOWER) + len(UPPER) + len(DIGITS)                         # letters + digits
PU0, PU1 = GR1, GR1 + len(PUNCT)
MU0, MU1 = PU1, PU1 + len(MUSIC)
assert MU0 == V_OLD and MU1 == V


def tier_of(i: int) -> str:
    return "sp" if i < PH0 else "ph" if i < PH1 else "gr" if i < GR1 else "pu" if i < PU1 else "mu"


def phone_id(p: str, initial: bool) -> int:
    return ID[("^" if initial else "") + p]


def show(i: int) -> str:
    t = TOKENS[i]
    if tier_of(i) != "ph":
        return t
    ini, p = t.startswith("^"), t.lstrip("^")
    base = p[:-1] if p[-1] in "01" else p
    s = IPA.get(base, base) + ("ˈ" if p.endswith("1") else "")
    return ("#" if ini else "") + s


# ------------------------------------------------------------------ g2p

ACC = {"ά": "α", "έ": "ε", "ή": "η", "ί": "ι", "ό": "ο", "ύ": "υ", "ώ": "ω", "ΐ": "ϊ", "ΰ": "ϋ"}
VOICED_CONS = set("βγδζλμνρ")
VOICELESS = set("πτκφθχσςξψ")
FRONT = ("e", "i")


def _norm(w: str) -> str:
    return unicodedata.normalize("NFC", w.lower())


def g2p_word(w: str) -> list[tuple[str, int, int]]:
    """one (lowercase) word -> [(phone, letter_start, letter_end)], vowels carry stress 0/1."""
    s = _norm(w)
    n = len(s)
    out: list[list] = []                       # [phone, a, b]
    base = [ACC.get(ch, ch) for ch in s]
    stressed = [ch in ACC and ch not in "ϊϋ" for ch in s]
    dia = [ch in "ϊϋΐΰ" for ch in s]
    i = 0

    def at(k):
        return base[k] if 0 <= k < n else ""

    def next_sound_voiced(k):
        c = at(k)
        return c != "" and (c in "αεηιουω" or c in VOICED_CONS)

    while i < n:
        c, c2 = base[i], at(i + 1)
        # a digraph is broken by dialytika on the 2nd letter or by a tonos on the 1st (τσάι = ts-a-i)
        two = c + c2 if not ((i + 1 < n and dia[i + 1]) or (stressed[i] and c in "αεου" and c2 in "ιυ")) else ""
        st = stressed[i] or (i + 1 < n and stressed[i + 1] and two in ("αι", "ει", "οι", "υι", "ου", "αυ", "ευ", "ηυ"))
        # vowel digraphs
        if two in ("αι",):
            out.append(["e" + "01"[st], i, i + 2]); i += 2; continue
        if two in ("ει", "οι", "υι"):
            out.append(["i" + "01"[st], i, i + 2]); i += 2; continue
        if two == "ου":
            out.append(["u" + "01"[st], i, i + 2]); i += 2; continue
        if two in ("αυ", "ευ", "ηυ"):
            v = {"α": "a", "ε": "e", "η": "i"}[c]
            out.append([v + "01"[stressed[i]], i, i + 1])
            out.append(["v" if next_sound_voiced(i + 2) else "f", i + 1, i + 2]); i += 2; continue
        # consonant digraphs
        if two == "μπ":
            out.append(["b", i, i + 2]); i += 2; continue
        if two == "ντ":
            out.append(["d", i, i + 2]); i += 2; continue
        if two in ("γκ", "γγ"):
            if i > 0 and two == "γγ":
                out.append(["ng", i, i + 1])
            out.append(["g", i if not (i > 0 and two == "γγ") else i + 1, i + 2]); i += 2; continue
        if two in ("γχ", "γξ"):
            out.append(["ng", i, i + 1]); i += 1; continue
        if two == "τσ":
            out.append(["ts", i, i + 2]); i += 2; continue
        if two == "τζ":
            out.append(["dz", i, i + 2]); i += 2; continue
        if c == c2 and c in "βκλμνπρστφχ":           # double consonant
            i += 1; continue
        # single letters
        if c in "αεηιουω":
            v = {"α": "a", "ε": "e", "η": "i", "ι": "i", "ο": "o", "υ": "i", "ω": "o"}[c]
            out.append([v + "01"[stressed[i]], i, i + 1]); i += 1; continue
        if c in "ϊϋ":
            out.append(["i" + "01"[stressed[i] or s[i] in "ΐΰ"], i, i + 1]); i += 1; continue
        m = {"β": "v", "γ": "gh", "δ": "dh", "ζ": "z", "θ": "th", "κ": "k", "λ": "l", "μ": "m", "ν": "n",
             "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "φ": "f", "χ": "x"}
        if c in m:
            p = m[c]
            if c == "σ" and at(i + 1) in VOICED_CONS:
                p = "z"
            out.append([p, i, i + 1]); i += 1; continue
        if c == "ξ":
            out.append(["k", i, i + 1]); out.append(["s", i, i + 1]); i += 1; continue
        if c == "ψ":
            out.append(["p", i, i + 1]); out.append(["s", i, i + 1]); i += 1; continue
        i += 1                                                         # anything else: no sound

    # palatalisation and glides: consonant + unstressed i + vowel -> palatal consonant (+ glide)
    res: list[list] = []
    k = 0
    while k < len(out):
        p = out[k]
        nxt = out[k + 1] if k + 1 < len(out) else None
        nn = out[k + 2] if k + 2 < len(out) else None
        if (nxt and nxt[0] == "i0" and nn and nn[0][0] in VOWELS and p[0] in CONSONANTS
                and nxt[2] - nxt[1] == 1 and k > 0 or (nxt and nxt[0] == "i0" and nn and nn[0][0] in VOWELS and p[0] in CONSONANTS and k == 0)):
            pal = {"k": "c", "g": "j", "x": "xj", "gh": "ghj", "n": "nj", "l": "lj"}.get(p[0])
            if pal:
                res.append([pal, p[1], nxt[2]]); k += 2; continue
            if p[0] in ("p", "t", "f", "th", "s", "ts"):
                res.append(p); res.append(["xj", nxt[1], nxt[2]]); k += 2; continue
            if p[0] in ("b", "d", "v", "dh", "z", "m", "r", "dz"):
                res.append(p); res.append(["ghj", nxt[1], nxt[2]]); k += 2; continue
        # velars before front vowels
        if nxt and nxt[0][0] in FRONT and nxt[0][0] in VOWELS:
            pal = {"k": "c", "g": "j", "x": "xj", "gh": "ghj"}.get(p[0])
            if pal:
                res.append([pal, p[1], p[2]]); k += 1; continue
        res.append(p); k += 1
    return [(p, a, b) for p, a, b in res]


WORD_RE = re.compile(r"[α-ωάέήίόύώϊϋΐΰςΑ-ΩΆΈΉΊΌΎΏΪΫ]+|[0-9]+|[^\sα-ωάέήίόύώϊϋΐΰςΑ-ΩΆΈΉΊΌΎΏΪΫ0-9]|\s+")


def tokenize_text(text: str) -> list[tuple[str, str]]:
    """text -> [(kind, string)], kind in word / num / punct / space"""
    out = []
    for m in WORD_RE.finditer(unicodedata.normalize("NFC", text)):
        t = m.group(0)
        kind = "space" if t.isspace() else "word" if t[0].isalpha() else "num" if t[0].isdigit() else "punct"
        out.append((kind, " " if kind == "space" else t))
    return out


def g2p(text: str) -> list[dict]:
    """text -> words: [{"text", "phones": [(phone_token_id, letter_a, letter_b)], "kind"}]"""
    words = []
    for kind, t in tokenize_text(text):
        if kind == "word":
            ph = g2p_word(t)
            words.append({"kind": kind, "text": t,
                          "phones": [(phone_id(p, j == 0), a, b) for j, (p, a, b) in enumerate(ph)]})
        else:
            words.append({"kind": kind, "text": t, "phones": []})
    return words


def char_id(ch: str) -> int:
    if ch.isspace():
        return ID[" "]
    return ID.get(ch, ID.get({"’": "'", "‘": "'", "“": "\"", "”": "\"", ";": ";", "΄": "'", "?": ";"}.get(ch, ""), ID["<unk>"]))


if __name__ == "__main__":
    print("V =", V, {"phones": PH1 - PH0, "letters+digits": GR1 - GR0, "punct": PU1 - PU0, "music": MU1 - MU0})
    for s in ["Παππού, κάτι πετάει έξω!", "Γιατί τη λένε πεταλούδα;", "Η πεταλούδα αλλάζει χρώμα.",
              "παιδιά ήλιος χρονιά άγγελος ευχαριστώ αυγό ποιος μπαμπάς ντομάτα τσάι τζάμι κερί γέρος χέρι καΐκι"]:
        print(s)
        for w in g2p(s):
            if w["kind"] == "word":
                print("   ", w["text"], " ".join(show(i) for i, _, _ in w["phones"]))
