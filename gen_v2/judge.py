"""LLM-as-judge for dialogue replies + its calibration.

A judge scores one reply given its context (1-5: fits/answers/true/age-appropriate).
Calibration: real next reply vs. two kinds of fakes, per context:
  shuffled   - reply taken from another episode         (easy: off-topic)
  misplaced  - reply from the same episode, other turn  (hard: on-topic but doesn't answer)
Reports per judge: mean score per kind, AUC(real vs fake), pairwise accuracy, parse failures.
Also writes human_pairs.md: 30 items for a human to score, to measure judge/human agreement.

  .venv/bin/python gen_v2/judge.py calibrate --models gpt-oss-120b,qwen/qwen4-35b-a3b --n 60
Server: OpenAI-compatible (LM Studio on hs-apu128-1). WSL can't resolve .local -> use the IP.
"""
import argparse, asyncio, json, os, random, re, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("KAIROS_LLM_URL", "http://localhost:1234/v1")   # set in .env.local

SYSTEM = """Είσαι αυστηρός κριτής διαλόγων στα ελληνικά. Σου δίνεται η αρχή μιας συνομιλίας και η ΕΠΟΜΕΝΗ απάντηση.
Κρίνε ΜΟΝΟ την επόμενη απάντηση, με κλίμακα 1-5:
5 = ταιριάζει απόλυτα: απαντά σε ό,τι ειπώθηκε ακριβώς πριν, είναι αληθινή, φυσική, κατάλληλη για την περίσταση
4 = καλή, με μικρή αδυναμία
3 = σχετική αλλά δεν απαντά ακριβώς ή είναι γενικόλογη
2 = σχεδόν άσχετη ή λάθος
1 = άσχετη, ακατάληπτη ή ακατάλληλη
Απάντησε ΜΟΝΟ με JSON: {"score": <1-5>, "why": "<έως 12 λέξεις>"}"""


def post(model, messages, max_tokens=600):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    body["reasoning_effort"] = "low" if "gpt-oss" in model else "none"   # LM Studio: "none" disables Qwen thinking
    req = urllib.request.Request(f"{BASE}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["choices"][0]["message"].get("content") or ""


def load(model, ctx=8192):
    """LM Studio loads with the model's max context (256k-1M) by default and fails; load explicitly.
    Each load call adds an instance (model:2 ...), so skip if already loaded."""
    try:
        ms = json.load(urllib.request.urlopen(BASE.replace("/v1", "/api/v0/models"), timeout=30))["data"]
        if any(m["id"] == model and m.get("state") == "loaded" for m in ms):
            print(model, "already loaded", flush=True)
            return
    except Exception:
        pass
    req = urllib.request.Request(BASE.replace("/v1", "/api/v1/models/load"),
                                 data=json.dumps({"model": model, "context_length": ctx}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        print(model, json.load(urllib.request.urlopen(req, timeout=900)).get("status"), flush=True)
    except Exception as ex:
        print(model, "load:", ex, flush=True)


def parse(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", txt, re.S)
    if not m:
        return None
    try:
        s = int(json.loads(m.group(0))["score"])
        return s if 1 <= s <= 5 else None
    except Exception:
        return None


def _c(s):
    return re.sub(r"\s*\[[A-Z_]+\]\s*", " ", s).strip()


def render_ctx(turns, names):
    return "\n".join(f"{names[t['who']]}: {_c(t['text'])}" for t in turns)


def load_items(n, seed):
    """-> list of (context_text, speaker_name, {real, shuffled, misplaced})"""
    rng = random.Random(seed)
    eps = []
    # v2 child dialogues: adult answers the child (and vice versa)
    for l in open(ROOT / "gen_v2/child_episodes.jsonl"):
        e = json.loads(l)
        adult = e.get("adult", "η μαμά").split()[-1].capitalize()
        eps.append(([{"who": t["who"], "text": t["text"]} for t in e["turns"]],
                    {"child": "Παιδί", "adult": adult}))
    # poc1 story dialogues: skip the story turn itself (too long), keep the Q&A
    lines = open(ROOT / "episodes.jsonl").readlines()
    for l in rng.sample(lines, 60):
        e = json.loads(l)
        tt = [{"who": "adult" if t["role"] == "user" else "child", "text": t["text"]} for t in e["turns"]]
        tt[0]["text"] = " ".join(tt[0]["text"].split()[:60]) + (" …" if len(tt[0]["text"].split()) > 60 else "")
        eps.append((tt, {"adult": "Αφηγητής", "child": "Βοηθός"}))
    items = []
    for _ in range(n * 4):
        if len(items) >= n:
            break
        i = rng.randrange(len(eps))
        turns, names = eps[i]
        if len(turns) < 4:
            continue
        k = rng.randrange(2, len(turns))                 # judge turn k given turns[:k]
        real = turns[k]
        same = [t for j, t in enumerate(turns) if t["who"] == real["who"] and abs(j - k) >= 2]
        other_eps = [e for j, e in enumerate(eps) if j != i]
        o_turns = rng.choice(other_eps)[0]
        shuf = [t for t in o_turns[1:] if t["who"] == real["who"]]
        if not same or not shuf:
            continue
        items.append({"ctx": render_ctx(turns[:k], names), "who": names[real["who"]],
                      "real": _c(real["text"]), "shuffled": _c(rng.choice(shuf)["text"]), "misplaced": _c(rng.choice(same)["text"])})
    return items


def auc(pos, neg):
    w = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return w / max(1, len(pos) * len(neg))


async def judge_all(model, jobs, conc):
    """resumable: every verdict is appended to gen_v2/judge_cache/<model>.jsonl keyed by the prompt hash"""
    import hashlib
    cdir = ROOT / "gen_v2/judge_cache"; cdir.mkdir(exist_ok=True)
    cfile = cdir / (model.replace("/", "_") + ".jsonl")
    cache = {}
    if cfile.exists():
        for l in open(cfile):
            r = json.loads(l); cache[r["h"]] = r["s"]
    hs = [hashlib.sha1(json.dumps(m, ensure_ascii=False).encode()).hexdigest()[:16] for m in jobs]
    out = [cache.get(h) for h in hs]
    print(f"  {model}: {sum(o is not None for o in out)}/{len(jobs)} cached", flush=True)
    sem = asyncio.Semaphore(conc)
    done = [0]

    async def one(i, msgs):
        if out[i] is not None:
            return
        async with sem:
            for _ in range(2):
                try:
                    out[i] = parse(await asyncio.to_thread(post, model, msgs))
                except Exception as ex:
                    print("  err", type(ex).__name__, ex)
                if out[i] is not None:
                    with open(cfile, "a") as f:
                        f.write(json.dumps({"h": hs[i], "s": out[i]}) + "\n")
                    done[0] += 1
                    if done[0] % 20 == 0:
                        print(f"  {model}: +{done[0]}", flush=True)
                    return
    await asyncio.gather(*(one(i, m) for i, m in enumerate(jobs)))
    return out


def calibrate(a):
    items = load_items(a.n, a.seed)
    print(f"{len(items)} contexts x 3 replies")
    kinds = ["real", "shuffled", "misplaced"]
    jobs, keys = [], []
    for i, it in enumerate(items):
        for k in kinds:
            jobs.append([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Συνομιλία:\n{it['ctx']}\n\nΕπόμενη απάντηση ({it['who']}): {it[k]}"}])
            keys.append((i, k))
    res = {}
    for model in a.models.split(","):
        load(model)
        t0 = time.time()
        sc = asyncio.run(judge_all(model, jobs, a.concurrency))
        by = {k: [s for (i, kk), s in zip(keys, sc) if kk == k and s is not None] for k in kinds}
        per = {}
        for (i, k), s in zip(keys, sc):
            per.setdefault(i, {})[k] = s
        pair = [(d["real"] > d[f]) + 0.5 * (d["real"] == d[f]) for d in per.values() for f in ("shuffled", "misplaced")
                if d.get("real") is not None and d.get(f) is not None]
        r = {"sec": round(time.time() - t0), "fail": sum(s is None for s in sc),
             **{f"mean_{k}": round(sum(v) / max(1, len(v)), 2) for k, v in by.items()},
             "auc_shuffled": round(auc(by["real"], by["shuffled"]), 3),
             "auc_misplaced": round(auc(by["real"], by["misplaced"]), 3),
             "pair_acc": round(sum(pair) / max(1, len(pair)), 3)}
        res[model] = {"summary": r, "scores": sc}
        print(model, r, flush=True)
    out = ROOT / "gen_v2/judge_calibration.json"
    out.write_text(json.dumps({"items": items, "keys": keys, "results": res}, ensure_ascii=False, indent=1))
    # human sheet: 30 random (context, reply) with hidden kind
    rng = random.Random(1)
    pick = rng.sample(range(len(keys)), min(30, len(keys)))
    with open(ROOT / "gen_v2/human_pairs.md", "w") as f:
        f.write("# Βαθμολόγησε κάθε «Επόμενη απάντηση» 1-5 (5 = ταιριάζει απόλυτα). Γράψε τον αριθμό στο [ ].\n\n")
        for n, j in enumerate(pick, 1):
            i, k = keys[j]
            f.write(f"## {n}  (id {j})\n```\n{items[i]['ctx']}\n```\n**Επόμενη ({items[i]['who']}):** {items[i][k]}\n\nΒαθμός: [ ]\n\n")
    print("->", out, "and gen_v2/human_pairs.md")


DIALOG_SYSTEM = """Είσαι αυστηρός κριτής ελληνικών διαλόγων για εκπαίδευση φωνητικού μοντέλου. Ο διάλογος είναι ανάμεσα σε ένα
παιδί 3-5 χρονών και έναν μεγάλο (γονιό, παππού, νηπιαγωγό...). Βαθμολόγησε 1-5 κάθε κριτήριο:
- greek: σωστά, φυσικά ελληνικά (γραμματική, σωστός ενικός/πληθυντικός, χωρίς ανύπαρκτες λέξεις)
- child: το παιδί μιλάει σαν πραγματικό παιδί 3-5 χρονών (σύντομα, αυθόρμητα, όχι σαν ενήλικας)
- facts: ό,τι εξηγεί ή βεβαιώνει ο ΜΕΓΑΛΟΣ είναι αληθινό (π.χ. σωστοί ήχοι ζώων, σωστές εξηγήσεις φαινομένων)
- flow: κάθε ατάκα απαντά στην προηγούμενη, ο διάλογος έχει συνοχή και φυσικό ρυθμό
Προσοχή:
- Τα λάθη, οι φαντασίες και τα παιχνίδια ρόλων του ΠΑΙΔΙΟΥ είναι φυσιολογικά και δεν μετράνε ως λάθη στα facts.
  Μετράει μόνο αν ο μεγάλος βεβαιώνει κάτι ψεύτικο ως αληθινό. Το παιχνίδι φαντασίας που ξεκάθαρα είναι παιχνίδι επιτρέπεται.
- Παιδικές λέξεις, υποκοριστικά, επιφωνήματα και ηχομιμητικά (τσουπ, μπαμ, γαβ) είναι σωστά ελληνικά.
  Χαρακτήρισε λέξη ανύπαρκτη μόνο αν είσαι βέβαιος· οι λέξεις μετράνε στο greek, όχι στο facts.
Απάντησε ΜΟΝΟ με JSON: {"greek":n,"child":n,"facts":n,"flow":n,"worst":"<το χειρότερο λάθος, έως 12 λέξεις>"}"""


def dialogues(a):
    import hashlib
    sets = {}
    for spec in a.files.split(","):
        name, f = spec.split("=")
        sets[name] = [json.loads(l) for l in open(ROOT / f)][: a.n]
    model = a.models.split(",")[0]
    load(model)
    cdir = ROOT / "gen_v2/judge_cache"; cdir.mkdir(exist_ok=True)
    cfile = cdir / ("dlg_" + model.replace("/", "_") + ".jsonl")
    cache = {}
    if cfile.exists():
        for l in open(cfile):
            r = json.loads(l); cache[r["h"]] = r["v"]

    def one(e):
        adult = e.get("adult", "ο μεγάλος").split()[-1].capitalize()
        txt = "\n".join(f"{'Παιδί' if t['who'] == 'child' else adult}: {t['text']}" for t in e["turns"])
        msgs = [{"role": "system", "content": DIALOG_SYSTEM}, {"role": "user", "content": txt}]
        h = hashlib.sha1(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()[:16]
        if h in cache:
            return cache[h]
        for _ in range(3):
            try:
                t = re.sub(r"<think>.*?</think>", "", post(model, msgs, 800), flags=re.S)
                v = json.loads(re.search(r"\{.*\}", t, re.S).group(0))
                if all(k in v for k in ("greek", "child", "facts", "flow")):
                    with open(cfile, "a") as f:
                        f.write(json.dumps({"h": h, "v": v}, ensure_ascii=False) + "\n")
                    return v
            except Exception as ex:
                print("  err", ex)
        return None

    async def run_all(eps):
        sem = asyncio.Semaphore(a.concurrency)
        async def g(e):
            async with sem:
                return await asyncio.to_thread(one, e)
        return await asyncio.gather(*(g(e) for e in eps))

    res = {}
    for name, eps in sets.items():
        vs = asyncio.run(run_all(eps))
        ok = [v for v in vs if v]
        res[name] = {k: round(sum(float(v[k]) for v in ok) / max(1, len(ok)), 2) for k in ("greek", "child", "facts", "flow")}
        res[name]["n"] = len(ok)
        print(name, res[name], flush=True)
        keep = []
        for e, v in zip(eps, vs):
            if v:
                print(f"   {e['id']} g{v['greek']} c{v['child']} f{v['facts']} fl{v['flow']}  {v.get('worst', '')}")
                if min(float(v[k]) for k in ("greek", "child", "facts", "flow")) >= a.keep_min:
                    keep.append({**e, "judge": {"model": model, **v}})
        res[name]["kept"] = len(keep)
        if a.out:
            out = ROOT / a.out.replace("{name}", name)
            with open(out, "w") as f:
                for e in keep:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            print(f"  kept {len(keep)}/{len(eps)} (all criteria >= {a.keep_min}) -> {out}")
    (ROOT / f"gen_v2/judge_dialogues_{model.replace('/', '_')}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["calibrate", "dialogues"])
    p.add_argument("--files", default="krikri=gen_v2/child_episodes.jsonl,qwen3=gen_v2/child_episodes_qwen3.jsonl")
    p.add_argument("--models", default="gpt-oss-120b,qwen/qwen4-35b-a3b")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--keep_min", type=float, default=4)
    p.add_argument("--out", default="", help="dialogues: write kept episodes, e.g. gen_v2/kept_{name}.jsonl")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    (calibrate if a.cmd == "calibrate" else dialogues)(a)

