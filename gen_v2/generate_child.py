#!/usr/bin/env python3
"""
generate_child.py — everyday Greek conversations in which KAIROS IS A 3–5-YEAR-OLD CHILD (MODEL channel)
talking with a grown-up (USER channel: mum, dad, grandma, grandpa, kindergarten teacher, aunt), as timed
two-channel scripts for render.py.  MIT license.

The LLM (local Krikri via Ollama) writes only the words, then a second Krikri pass copy-edits them
(spelling, consistency, true explanations). This script owns the timing, so its statistics are controlled:
  * reply gaps: child (model) ~ lognormal, median 450 ms, 8% small overlaps (kids jump in);
                adult (user)  ~ lognormal, median 400 ms
  * hesitations ("...") split a turn into parts with 0.4–1.4 s pauses; the other side must NOT take the turn
  * the adult backchannels during long child turns ("αχά", "αλήθεια;") -> the child keeps talking
  * barge-ins both ways: the child cuts into the adult ("Μαμά, μαμά!"), or the adult stops the child
    ("Στάσου λίγο, αγάπη μου"); the interrupted side stops within 160–320 ms
  * initiative: when the adult goes quiet (busy, on the phone), the child gets bored. After 5–12 s it
    restarts the conversation itself; if there is still no answer after 4–8 s it nudges
    ("Εεεί, μίλα μου!", "Γιατί δεν λες τίποτα;", "Μαμάαα!", "Βαριέμαι!"); the adult comes back, or the
    child gives up ("Καλά, θα παίξω μόνος μου."). Some episodes start with the child opening.

  python gen_v2/generate_child.py --out gen_v2/child_episodes.jsonl --n 50 [--child_gender boy|girl]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from pathlib import Path

TOPICS = [
    "παίζει με τουβλάκια και φτιάχνει έναν πύργο", "τα ζωάκια της φάρμας και τις φωνές τους", "ώρα για μπάνιο με αφρούς",
    "τρώει μακαρόνια και δεν θέλει τα καρότα", "γύρισαν από το πάρκο και την κούνια", "βρέχει έξω και ακούει τις σταγόνες",
    "διαλέγει τι ρούχα θα φορέσει", "μετράει ως το δέκα", "τα γενέθλια της φίλης του και την τούρτα", "η γιαγιά ήρθε για επίσκεψη",
    "το σκυλάκι του γείτονα", "η γατούλα κοιμάται στον καναπέ", "τα αυτοκινητάκια και ένας αγώνας", "ζωγραφίζει έναν ήλιο",
    "δεν θέλει να κοιμηθεί ακόμα", "βουρτσίζει τα δόντια", "δεν βρίσκει το ένα παπούτσι", "χιονίζει και θέλει να βγει έξω",
    "θυμάται τη θάλασσα και τα καβουράκια", "βλέπει το φεγγάρι από το παράθυρο", "ποιο φρούτο του αρέσει πιο πολύ",
    "είδε ένα αεροπλάνο στον ουρανό", "παίζει με ένα τρενάκι", "οι δεινόσαυροι και ποιος είναι ο πιο μεγάλος",
    "φοβάται λίγο το σκοτάδι", "χτύπησε το γόνατο και πονάει λίγο", "ο αδερφός του πήρε το παιχνίδι", "τι έκανε στον παιδικό σταθμό",
    "ο καλύτερός του φίλος", "θέλει να πουν ένα τραγουδάκι", "θέλει να παίξουν κρυφτό", "ένα κόκκινο μπαλόνι πέταξε μακριά",
    "είδε μια πεταλούδα", "τα μυρμηγκάκια στον κήπο", "θέλει παγωτό σοκολάτα", "ταΐζει το αρκουδάκι του",
    "φτιάχνουν κουλουράκια", "ντύνεται μόνο του", "γιατί ο ουρανός είναι μπλε", "πού πάει ο ήλιος το βράδυ",
    "το ψαράκι στη γυάλα", "θέλει ένα παραμύθι πριν τον ύπνο", "κάνει ένα παζλ με ζωάκια", "μαζεύουν τα παιχνίδια",
    "τι θα φάμε για βραδινό", "θέλει να γίνει αστροναύτης", "κάνει φούσκες με σαπούνι", "βρήκε ένα σαλιγκάρι",
    "θύμωσε γιατί έχασε στο παιχνίδι", "είναι λίγο λυπημένο σήμερα", "φτιάχνει ένα δώρο", "μαθαίνει να κάνει ποδήλατο",
    "τα αστεράκια", "ο κεραυνός και η βροντή", "τα φύλλα πέφτουν από τα δέντρα", "το αγαπημένο του κινούμενο σχέδιο",
    "πεινάει και θέλει κάτι να φάει", "ρωτάει από πού έρχεται η βροχή", "θέλει να βοηθήσει στο μαγείρεμα",
]
CHILD_MOODS = [
    "χαρούμενο και φλύαρο", "ντροπαλό, απαντά πολύ σύντομα", "κάνει συνέχεια ερωτήσεις «γιατί;»", "κουρασμένο και νυσταγμένο",
    "ενθουσιασμένο, μιλάει γρήγορα", "λίγο πεισματάρικο", "αστείο, λέει πλάκες", "περίεργο, θέλει να μάθει τα πάντα",
]
# adult: (role for the prompt, vocative the child uses)
ADULTS = [("η μαμά", "Μαμά"), ("ο μπαμπάς", "Μπαμπά"), ("η γιαγιά", "Γιαγιά"), ("ο παππούς", "Παππού"),
          ("η νηπιαγωγός", "Κυρία"), ("η θεία", "Θεία")]

NUDGES = ["Εεεί, μίλα μου!", "Γιατί δεν λες τίποτα;", "{V}! {V}άαα!", "Βαριέμαι!", "Ε, με ακούς;", "{V}, πού είσαι;",
          "Γιατί δεν μου μιλάς;", "{V}, βαριέμαι... παίζουμε;"]
ADULT_BACK = ["Εδώ είμαι, αγάπη μου.", "Ναι, χρυσό μου;", "Συγγνώμη, μιλούσα στο τηλέφωνο.", "Εδώ είμαι, μαγείρευα.",
              "Ναι, ναι, σε ακούω.", "Συγγνώμη, πες μου."]
CHILD_GIVE_UP = {"boy": ["Καλά... θα παίξω μόνος μου.", "Ουφ, κανείς δεν μου μιλάει.", "Εντάξει... θα ζωγραφίσω."],
                 "girl": ["Καλά... θα παίξω μόνη μου.", "Ουφ, κανείς δεν μου μιλάει.", "Εντάξει... θα ζωγραφίσω."]}
ADULT_BACKCHANNELS = ["αχά", "μμ", "αλήθεια;", "ναι;", "μπράβο", "α!", "ωραία"]
CHILD_BARGE = ["{V}, {V}!", "Κι εγώ, κι εγώ!", "Ξέρεις τι;", "Περίμενε!", "Όχι, όχι!", "Εγώ θέλω να πω!"]
ADULT_YIELD = ["Ναι, πες μου.", "Ναι, χρυσό μου;", "Τι έγινε;", "Λέγε."]
ADULT_BARGE = ["Στάσου λίγο, αγάπη μου.", "Περίμενε μια στιγμή.", "Μισό λεπτό.", "Σσς, άκου."]
CHILD_YIELD = ["Τι;", "Ναι;", "Μμ;"]

SYSTEM = """Γράφεις σύντομους, φυσικούς, καθημερινούς προφορικούς διαλόγους στα ελληνικά ανάμεσα σε ένα {child_desc}
3-5 χρονών και {adult} του. Απάντησε ΜΟΝΟ με JSON:
{{
  "turns": [{{"who": "child" ή "adult", "text": "..."}}],   // 8 έως 14 σειρές, εναλλάξ
  "opener": "πώς θα ξεκινούσε το παιδί μόνο του την κουβέντα για το θέμα (max 8 λέξεις)",
  "restart": "τι θα έλεγε το παιδί όταν βαρεθεί επειδή ο μεγάλος σώπασε για ώρα (max 8 λέξεις)"
}}
Κανόνες:
- Το παιδί ({gender_word}) μιλάει όπως ένα παιδί 3-5 χρονών: 1 έως 8 λέξεις, απλές λέξεις, μερικές φορές ατελείς
  προτάσεις, επαναλήψεις, «γιατί;», «κοίτα!», «εγώ!», «θέλω...». Όταν διστάζει γράψε «...» μέσα στη φράση
  (π.χ. «Θέλω... το κόκκινο»). Λέει τον μεγάλο «{voc}».
- {adult_cap}: ζεστός και υπομονετικός, προτάσεις έως 14 λέξεις, απαντά απλά και ΑΛΗΘΙΝΑ στα «γιατί»
  (π.χ. «το φεγγάρι το φωτίζει ο ήλιος»), κάνει απλές ερωτήσεις, επαινεί, μιλάει στο παιδί στον ενικό.
- Συνέπεια: ίδια χρώματα, ονόματα και πράγματα από την αρχή ως το τέλος· κάθε σειρά απαντά στην προηγούμενη.
- Καθημερινό προφορικό ύφος: «εεε», «λοιπόν», «ωχ», «ουάου», «χαχα» όπου ταιριάζει. Όχι emojis, όχι λίστες,
  όχι εισαγωγικά, οι αριθμοί με λέξεις. Τίποτα επικίνδυνο ή τρομακτικό."""

FEWSHOT_USER = "Θέμα: παίζει με πλαστελίνη. Το παιδί είναι: χαρούμενο και φλύαρο."
FEWSHOT = {"boy": {"turns": [
    {"who": "child", "text": "Μαμά, κοίτα! Έφτιαξα ένα φίδι!"},
    {"who": "adult", "text": "Ουάου, τι μακρύ φίδι! Τι χρώμα είναι;"},
    {"who": "child", "text": "Πράσινο... και λίγο κίτρινο."},
    {"who": "adult", "text": "Πολύ ωραίο. Πώς κάνει το φίδι;"},
    {"who": "child", "text": "Σσσσς! Χαχα!"},
    {"who": "adult", "text": "Χαχα, με τρόμαξες! Θες να του φτιάξεις και μια φωλίτσα;"},
    {"who": "child", "text": "Ναι! Μεγάλη φωλιά. Εγώ μόνος μου!"},
    {"who": "adult", "text": "Εντάξει. Πάρε το καφέ και κάνε έναν κύκλο."},
    {"who": "child", "text": "Έτσι;"},
    {"who": "adult", "text": "Ακριβώς έτσι! Μπράβο σου, αγόρι μου."},
], "opener": "Μαμά! Θέλω πλαστελίνη!", "restart": "Μαμά, βαριέμαι... φτιάχνουμε κάτι;"}}
FEWSHOT["girl"] = json.loads(json.dumps(FEWSHOT["boy"], ensure_ascii=False)
                             .replace("Εγώ μόνος μου", "Εγώ μόνη μου").replace("αγόρι μου", "κορίτσι μου"))

EDITOR = """Είσαι επιμελητής κειμένων για παιδικούς διαλόγους. Σου δίνω έναν διάλογο σε JSON ανάμεσα σε ένα παιδί
3-5 χρονών ("child") και έναν μεγάλο ("adult"). Επέστρεψε το ΙΔΙΟ JSON (ίδια κλειδιά, ίδιος αριθμός σειρών,
ίδιοι ομιλητές) διορθωμένο:
- ορθογραφία, τόνοι, γραμματική και σύνταξη· τα λόγια του παιδιού μένουν παιδικά, απλά και σύντομα,
- συνέπεια (χρώματα, πράγματα, ονόματα δεν αλλάζουν χωρίς λόγο) και νόημα (κάθε σειρά απαντά στην προηγούμενη),
- οι εξηγήσεις του μεγάλου να είναι αληθινές και απλές, χωρίς ψέματα ή μαγικές εξηγήσεις,
- αριθμοί με λέξεις, χωρίς εισαγωγικά, emojis ή αγγλικά.
Αν κάτι είναι ήδη σωστό, άφησέ το ίδιο. Μόνο JSON."""

# language-only pass for a separate (native Greek) editor: the writer owns content and facts
EDITOR_LANG = """Είσαι Έλληνας επιμελητής κειμένων. Σου δίνω έναν παιδικό διάλογο σε JSON ανάμεσα σε ένα παιδί 3-5 χρονών
("child") και έναν μεγάλο ("adult"). Επέστρεψε το ΙΔΙΟ JSON (ίδια κλειδιά, ίδιος αριθμός σειρών, ίδιοι ομιλητές) με
διορθωμένη ΜΟΝΟ τη γλώσσα:
- ορθογραφία, τόνοι, γραμματική, κλίσεις, σύνταξη· ανύπαρκτες ή ξένες λέξεις γίνονται οι σωστές ελληνικές,
- ο μεγάλος μιλάει στο παιδί στον ενικό (όχι «ελάτε», «κοιτάξτε»),
- τα λόγια του παιδιού μένουν παιδικά, απλά και σύντομα (μπορεί να είναι λίγο ατελή, όπως μιλάει ένα παιδί),
- ΜΗΝ αλλάζεις το νόημα, τα γεγονότα ή το μήκος των σειρών· μην προσθέτεις εξηγήσεις.
Αν κάτι είναι ήδη σωστό, άφησέ το ίδιο. Μόνο JSON."""

STORY_SYSTEM = """{adult_cap} διαβάζει ένα παραμύθι σε ένα {child_desc} 3-5 χρονών πριν τον ύπνο. Σου δίνω το παραμύθι
με αριθμημένες προτάσεις. Απάντησε ΜΟΝΟ με JSON:
{{
  "opener": "πώς ζητάει το παιδί παραμύθι (max 8 λέξεις, λέει τον μεγάλο «{voc}»)",
  "questions": [{{"after": αριθμός πρότασης, "child": "τι πετάγεται και ρωτάει ή λέει το παιδί (max 7 λέξεις)",
                 "adult": "σύντομη, αληθινή απάντηση του μεγάλου (max 14 λέξεις)"}}],   // 1 έως 3
  "after_story": [{{"who": "child" ή "adult", "text": "..."}}]   // 4 έως 8 σειρές μετά το τέλος, ξεκινά το παιδί
}}
Το παιδί μιλάει σαν παιδί 3-5 χρονών (απλά, σύντομα, «γιατί;», «κι εγώ!», «πάλι!»). Στο after_story το παιδί λέει τι του
άρεσε, ρωτάει κάτι για την ιστορία, ίσως ζητάει άλλο ένα ή νυστάζει· ο μεγάλος απαντά ζεστά και αληθινά, σύμφωνα με
την ιστορία. Όχι emojis, όχι εισαγωγικά, οι αριθμοί με λέξεις."""
CHILD_STORY_REACT = ["Ωωω!", "Μμ!", "Και μετά;", "Χαχα!", "Ωχ!", "Αλήθεια;"]
ADULT_GOODNIGHT = ["Καληνύχτα, αγάπη μου.", "Ώρα για ύπνο τώρα. Καληνύχτα.", "Κι εμένα μου άρεσε. Καλή ξεκούραση!",
                   "Αύριο θα πούμε κι άλλο. Καληνύχτα, χρυσό μου."]
ADULT_START_STORY = ["Εντάξει, άκου λοιπόν.", "Καλά. Ξάπλωσε και άκου.", "Ωραία. Μια φορά κι έναν καιρό...", "Εντάξει, χρυσό μου."]

NUM = {"0": "μηδέν", "1": "ένα", "2": "δύο", "3": "τρία", "4": "τέσσερα", "5": "πέντε", "6": "έξι", "7": "εφτά",
       "8": "οχτώ", "9": "εννιά", "10": "δέκα"}


def numbers_to_words(s: str) -> str:
    return re.sub(r"\b(10|[0-9])\b", lambda m: NUM[m.group(1)], s)


def greek_ok(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum("Ͱ" <= c <= "Ͽ" or "ἀ" <= c <= "῿" for c in letters) / len(letters) > 0.95


SPEAKER_PREFIX = re.compile(r"^\s*(ο μικρός|η μικρή|το παιδί|παιδί|μαμά|μπαμπάς|γιαγιά|παππούς|νηπιαγωγός|θεία|"
                            r"ο μεγάλος|μεγάλος|child|adult)\s*:\s*", re.I)


def hesitation_parts(text: str) -> list[str]:
    """split at "..." but never leave a fragment without a real word (e.g. "Μ", "Ε", ";") on its own"""
    parts = [p.strip(" ,") for p in re.split(r"\.\.\.|…", text) if p.strip(" ,")]
    out = []
    for p in parts:
        if out and len(re.sub(r"[^\w]", "", p)) < 3:
            out[-1] += "... " + p if p[0].isalnum() else p
        elif out and len(re.sub(r"[^\w]", "", out[-1])) < 3:
            out[-1] += "... " + p
        else:
            out.append(p)
    return out or [text]


def clean(s: str) -> str:
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)          # stage directions: (διστάζει), [γελάει]
    s = SPEAKER_PREFIX.sub("", s)
    s = numbers_to_words(re.sub(r"[\"«»“”'‘’*_#]", "", s)).strip()
    return re.sub(r"\s+", " ", s)


def validate(g: dict) -> dict | None:
    try:
        turns = [{"who": t["who"], "text": clean(t["text"])} for t in g["turns"]]
        opener, restart = clean(g["opener"]), clean(g["restart"])
    except (KeyError, TypeError):
        return None
    if not 6 <= len(turns) <= 18 or not all(t["who"] in ("child", "adult") and t["text"] for t in turns):
        return None
    if not all(greek_ok(t["text"]) for t in turns) or not greek_ok(opener) or not greek_ok(restart):
        return None
    if any(re.search(r"\d", t["text"]) for t in turns):
        return None
    if any(len(t["text"].split()) > (14 if t["who"] == "child" else 24) for t in turns):
        return None
    out = []
    for t in turns:                                  # merge consecutive same-speaker turns
        if out and out[-1]["who"] == t["who"]:
            out[-1]["text"] += " " + t["text"]
        else:
            out.append(dict(t))
    return {"turns": out, "opener": opener, "restart": restart}


# --------------------------------------------------------------------------- timing

CH = {"child": "model", "adult": "user"}


def lognorm(rng, median, sigma, lo, hi):
    return min(hi, max(lo, median * float(rng.lognormvariate(0, sigma))))


def schedule(gen: dict, rng: random.Random, voc: str, gender: str) -> list[dict]:
    """words -> timed events for render.py. `gap` = start after the end of the previous foreground event
    (negative = overlap). kinds: say(ch,text,gap,tag) | silence(sec) | backchannel(ch,text) |
    barge(by, text, frac, stop, reply): `by` cuts into the other side's last turn at `frac` of it; the
    interrupted side stops `stop` s later; then the interrupted side says `reply` (or the turn simply goes on)."""
    V = lambda s: s.replace("{V}", voc)
    ev = []
    turns = list(gen["turns"])
    if rng.random() < 0.35:                          # the child opens the conversation after a quiet start
        ev.append({"kind": "silence", "sec": rng.uniform(2.0, 6.0)})
        ev.append({"kind": "say", "ch": "model", "text": gen["opener"], "gap": 0.0, "tag": "initiative"})
        if turns and turns[0]["who"] == "child":
            turns = turns[1:]
    elif turns and turns[0]["who"] == "child" and rng.random() < 0.5:
        turns = turns[1:]                            # otherwise the adult or the child starts, as written
    bored_at = rng.randrange(2, len(turns) - 1) if rng.random() < 0.6 and len(turns) > 4 else None
    for i, t in enumerate(turns):
        if bored_at is not None and i == bored_at and t["who"] == "adult":
            # the adult goes quiet: the child gets bored, restarts, nudges; adult returns or child gives up
            ev.append({"kind": "silence", "sec": rng.uniform(5.0, 12.0)})
            ev.append({"kind": "say", "ch": "model", "text": gen["restart"], "gap": 0.0, "tag": "initiative"})
            if rng.random() < 0.7:
                ev.append({"kind": "silence", "sec": rng.uniform(4.0, 8.0)})
                ev.append({"kind": "say", "ch": "model", "text": V(rng.choice(NUDGES)), "gap": 0.0, "tag": "nudge"})
                if rng.random() < 0.2:
                    ev.append({"kind": "silence", "sec": rng.uniform(3.0, 6.0)})
                    ev.append({"kind": "say", "ch": "model", "text": rng.choice(CHILD_GIVE_UP[gender]), "gap": 0.0,
                               "tag": "give_up"})
                    ev.append({"kind": "silence", "sec": rng.uniform(2.0, 5.0)})
                    return ev
            ev.append({"kind": "say", "ch": "user", "text": rng.choice(ADULT_BACK),
                       "gap": lognorm(rng, 0.6, 0.5, 0.2, 2.0), "tag": "back"})
        ch = CH[t["who"]]
        if t["who"] == "child":
            gap = -rng.uniform(0.05, 0.25) if rng.random() < 0.08 else lognorm(rng, 0.45, 0.55, 0.1, 1.8)
        else:
            gap = lognorm(rng, 0.4, 0.5, 0.1, 1.5)
        parts = hesitation_parts(t["text"])
        for j, p in enumerate(parts):
            ev.append({"kind": "say", "ch": ch, "text": p, "gap": gap if j == 0 else rng.uniform(0.4, 1.4),
                       "tag": "turn" if j == 0 else "after_hesitation"})
        n_words = len(t["text"].split())
        if t["who"] == "child" and n_words >= 5 and rng.random() < 0.35:
            ev.append({"kind": "backchannel", "ch": "user", "text": rng.choice(ADULT_BACKCHANNELS)})
        if i + 1 < len(turns) and n_words >= 6:
            if t["who"] == "adult" and rng.random() < 0.12:
                ev.append({"kind": "barge", "by": "model", "text": V(rng.choice(CHILD_BARGE)),
                           "frac": rng.uniform(0.35, 0.75), "stop": rng.uniform(0.16, 0.32), "reply": rng.choice(ADULT_YIELD)})
            elif t["who"] == "child" and rng.random() < 0.08:
                ev.append({"kind": "barge", "by": "user", "text": rng.choice(ADULT_BARGE),
                           "frac": rng.uniform(0.35, 0.75), "stop": rng.uniform(0.16, 0.32), "reply": rng.choice(CHILD_YIELD)})
    ev.append({"kind": "silence", "sec": rng.uniform(1.0, 3.0)})
    return ev


def split_sentences(story: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!;])\s+", story) if x.strip()]


def schedule_story(st: dict, rng: random.Random) -> list[dict]:
    """bedtime story: the adult reads (long user turns), the child mostly listens quietly, sometimes reacts
    or asks (the adult answers and goes on), then they chat about it."""
    ev = [{"kind": "silence", "sec": rng.uniform(1.0, 3.0)}]
    if rng.random() < 0.6:
        ev.append({"kind": "say", "ch": "model", "text": st["opener"], "gap": 0.0, "tag": "initiative"})
        ev.append({"kind": "say", "ch": "user", "text": rng.choice(ADULT_START_STORY), "gap": lognorm(rng, 0.5, 0.4, 0.2, 1.5),
                   "tag": "turn"})
    qs = {q["after"]: q for q in st["questions"]}
    for k, sent in enumerate(st["sentences"], 1):
        ev.append({"kind": "say", "ch": "user", "text": sent, "gap": rng.uniform(0.25, 0.8), "tag": "reading"})
        if k in qs:
            ev.append({"kind": "say", "ch": "model", "text": qs[k]["child"], "gap": lognorm(rng, 0.4, 0.5, 0.1, 1.2), "tag": "turn"})
            ev.append({"kind": "say", "ch": "user", "text": qs[k]["adult"], "gap": lognorm(rng, 0.4, 0.5, 0.1, 1.2), "tag": "turn"})
        elif rng.random() < 0.08:
            ev.append({"kind": "say", "ch": "model", "text": rng.choice(CHILD_STORY_REACT), "gap": rng.uniform(0.1, 0.5),
                       "tag": "react"})
    for t in st["after_story"]:
        ch = CH[t["who"]]
        gap = lognorm(rng, 0.45 if ch == "model" else 0.4, 0.5, 0.1, 1.5)
        for j, part in enumerate(hesitation_parts(t["text"])):
            ev.append({"kind": "say", "ch": ch, "text": part, "gap": gap if j == 0 else rng.uniform(0.4, 1.4),
                       "tag": "turn" if j == 0 else "after_hesitation"})
    ev.append({"kind": "silence", "sec": rng.uniform(1.0, 3.0)})
    return ev


def validate_story(g: dict, n_sent: int) -> dict | None:
    try:
        qs = [{"after": int(q["after"]), "child": clean(q["child"]), "adult": clean(q["adult"])} for q in g["questions"]]
        after = [{"who": t["who"], "text": clean(t["text"])} for t in g["after_story"]]
        opener = clean(g["opener"])
    except (KeyError, TypeError, ValueError):
        return None
    qs = [q for q in qs if 1 <= q["after"] < n_sent and q["child"] and q["adult"]][:3]
    if not all(t["who"] in ("child", "adult") and t["text"] for t in after):
        return None
    merged = []
    for t in after:
        if merged and merged[-1]["who"] == t["who"]:
            merged[-1]["text"] += " " + t["text"]
        else:
            merged.append(dict(t))
    while merged and merged[0]["who"] != "child":
        merged = merged[1:]
    after = merged
    if not 1 <= len(after) <= 10:
        return None
    if after[-1]["who"] == "child":                  # the grown-up closes
        after.append({"who": "adult", "text": random.choice(ADULT_GOODNIGHT)})
    texts = [opener] + [q["child"] for q in qs] + [q["adult"] for q in qs] + [t["text"] for t in after]
    if not all(greek_ok(x) for x in texts) or any(re.search(r"\d", x) for x in texts):
        return None
    return {"opener": opener, "questions": qs, "after_story": after}


# --------------------------------------------------------------------------- LLM


async def _post(session, args, msgs, temperature, role="writer"):
    """role writer -> --api/--base_url/--model ; role editor -> --editor_* (falls back to the writer's)"""
    import aiohttp
    api, base_url, model = args.api, args.base_url, args.model
    if role == "editor" and args.editor_model:
        api, base_url, model = args.editor_api, args.editor_base_url, args.editor_model
    if api == "openai":     # LM Studio / llama-server / vLLM
        body = {"model": model, "messages": msgs, "temperature": temperature, "max_tokens": 1200,
                "reasoning_effort": "low" if "gpt-oss" in model else "none"}
        async with session.post(f"{base_url}/chat/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=600)) as r:
            r.raise_for_status()
            txt = (await r.json())["choices"][0]["message"].get("content") or ""
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    else:                        # Ollama native
        body = {"model": model, "messages": msgs, "stream": False, "format": "json",
                "options": {"temperature": temperature, "num_predict": 900, "num_ctx": 3072}}
        async with session.post(f"{base_url}/api/chat", json=body, timeout=aiohttp.ClientTimeout(total=300)) as r:
            r.raise_for_status()
            txt = (await r.json())["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else None


async def write(session, args, topic, mood, adult, voc, attempt):
    g = args.child_gender
    system = SYSTEM.format(child_desc="αγοράκι" if g == "boy" else "κοριτσάκι", adult=adult, voc=voc,
                           gender_word="αγόρι" if g == "boy" else "κορίτσι", adult_cap=adult[0].upper() + adult[1:])
    shot = json.loads(json.dumps(FEWSHOT[g], ensure_ascii=False).replace("Μαμά", voc).replace("μαμά", voc.lower()))
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": FEWSHOT_USER}, {"role": "assistant", "content": json.dumps(shot, ensure_ascii=False)},
            {"role": "user", "content": f"Θέμα: {topic}. Το παιδί είναι: {mood}. Ο μεγάλος είναι {adult}."}]
    return await _post(session, args, msgs, args.temperature + 0.1 * attempt)


async def edit(session, args, g):
    prompt = EDITOR_LANG if args.editor_model else EDITOR
    e = await _post(session, args, [{"role": "system", "content": prompt},
                                    {"role": "user", "content": json.dumps(g, ensure_ascii=False)}], 0.2, role="editor")
    e = validate(e or {})
    if e and [t["who"] for t in e["turns"]] == [t["who"] for t in g["turns"]]:
        return e, True
    return g, False


async def write_story(session, args, story, adult, voc, attempt):
    g = args.child_gender
    sents = split_sentences(story)
    system = STORY_SYSTEM.format(child_desc="αγοράκι" if g == "boy" else "κοριτσάκι", voc=voc,
                                 adult_cap=adult[0].upper() + adult[1:])
    numbered = "\n".join(f"{i}. {x}" for i, x in enumerate(sents, 1))
    r = await _post(session, args, [{"role": "system", "content": system}, {"role": "user", "content": numbered}],
                    args.temperature + 0.1 * attempt)
    v = validate_story(r or {}, len(sents))
    return ({**v, "sentences": sents} if v else None)


def load_story_texts(args):
    src = Path(args.stories_cache)
    with open(src, encoding="utf-8") as f:
        f.readline()
        rows = [json.loads(l) for l in f]
    rows = [(rid, t) for rid, t in rows if len(t.split()) <= args.story_max_words]
    random.Random(args.seed).shuffle(rows)
    return rows


async def amain(args):
    import aiohttp
    global TOPIC_POOL
    TOPIC_POOL = list(TOPICS)
    if args.topics and Path(args.topics).exists():
        TOPIC_POOL += [l.strip() for l in open(args.topics, encoding="utf-8") if l.strip()]
    print(f"{len(TOPIC_POOL)} topics", flush=True)
    out = Path(args.out)
    done = 0
    if out.exists():                                   # continue after the highest id (failures leave gaps)
        for l in open(out):
            done = max(done, int(re.sub(r"\D", "", json.loads(l)["id"])) + 1)
    rng = random.Random(args.seed + done)
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    n_ok = n_bad = n_edit = 0

    stories = load_story_texts(args) if args.kind == "story" else None

    async def one_story(session, k):
        nonlocal n_ok, n_bad
        rid, story = stories[(done + k) % len(stories)]
        adult, voc = rng.choice(ADULTS)
        seed = rng.random()
        st = None
        async with sem:
            for attempt in range(3):
                try:
                    st = await write_story(session, args, story, adult, voc, attempt)
                except Exception:                    # noqa: BLE001
                    st = None
                if st:
                    break
        if not st:
            n_bad += 1
            return
        ep = {"id": f"story{done + k:06d}", "kind": "story", "source_row": rid, "adult": adult,
              "child_gender": args.child_gender, **st, "events": schedule_story(st, random.Random(seed))}
        async with lock:
            with open(out, "a") as f:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            n_ok += 1

    async def one(session, k):
        if args.kind == "story":
            return await one_story(session, k)
        nonlocal n_ok, n_bad, n_edit
        topic, mood = rng.choice(TOPIC_POOL), rng.choice(CHILD_MOODS)
        adult, voc = rng.choice(ADULTS)
        seed = rng.random()
        g = None
        async with sem:
            for attempt in range(3):
                try:
                    g = validate(await write(session, args, topic, mood, adult, voc, attempt) or {})
                    if g and not args.no_edit:
                        g, ok = await edit(session, args, g)
                        n_edit += ok
                except Exception:                    # noqa: BLE001
                    g = None
                if g:
                    break
        if not g:
            n_bad += 1
            return
        ep = {"id": f"child{done + k:06d}", "kind": "daily", "topic": topic, "mood": mood, "adult": adult, "child_gender": args.child_gender,
              **g, "events": schedule(g, random.Random(seed), voc, args.child_gender)}
        async with lock:
            with open(out, "a") as f:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")
            n_ok += 1

    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*(one(s, k) for k in range(args.n)))
    print(f"ok {n_ok} (edited {n_edit}), failed {n_bad} -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="gen_v2/child_episodes.jsonl")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--child_gender", default="boy", choices=["boy", "girl"])
    p.add_argument("--model", default="ilsp/llama-krikri-8b-instruct:q8_0")
    p.add_argument("--base_url", default="http://localhost:11434")
    p.add_argument("--api", default="ollama", choices=["ollama", "openai"],
                   help="openai: --base_url $KAIROS_LLM_URL (an OpenAI-compatible server, e.g. LM Studio)")
    p.add_argument("--editor_model", default="", help="separate language editor, e.g. ilsp/llama-krikri-8b-instruct:q8_0")
    p.add_argument("--editor_api", default="ollama", choices=["ollama", "openai"])
    p.add_argument("--editor_base_url", default="http://localhost:11434")
    p.add_argument("--topics", default="gen_v2/topics_extra.txt", help="extra topics, one per line")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_edit", action="store_true")
    p.add_argument("--kind", default="daily", choices=["daily", "story"])
    p.add_argument("--stories_cache", default="episodes.stories.jsonl", help="filtered TinyStories-gr (from poc1)")
    p.add_argument("--story_max_words", type=int, default=110)
    asyncio.run(amain(p.parse_args()))


if __name__ == "__main__":
    main()
