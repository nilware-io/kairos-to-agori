#!/usr/bin/env python3
"""
generate_dialogues.py — Greek TinyStories -> spoken story-understanding dialogues (JSONL for prepare_data.py),
                        using a local open-weights LLM (Ollama native API, or any OpenAI-compatible server).

  # 1) serve a Greek-capable model locally, e.g.
  ollama pull ilsp/llama-krikri-8b-instruct:q8_0          # OLLAMA_NUM_PARALLEL=8 for throughput (see README notes)
  # 2) generate
  python generate_dialogues.py --out episodes.jsonl --n 30000
  python generate_dialogues.py --out episodes.jsonl --n 30000      # rerun = resume

Each episode: the USER narrates a short story (alexliap/tinystories-gr, quality score >= --min_score,
<= --max_words words), the MODEL reacts, then answers comprehension questions, sometimes retells
the story. Barge-ins are placed by this script, not the LLM, so their rate and position are
controlled: [INTERRUPT] goes inside a model turn and the next user turn cuts in, either with a
new question ("Περίμενε! ...") or a stop request (model then says only "Εντάξει.").

The LLM is asked for JSON {ack, summary, qa:[{q,a}]}; output is checked (Greek script, sizes,
answers grounded in the story via word-stem overlap) and episodes are trimmed to fit the
estimated speaking-time budget (--max_seconds, default fits the 82 s model context).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
import unicodedata
from pathlib import Path

INTERRUPT = "[INTERRUPT]"

SYSTEM_PROMPT = """You write short spoken dialogues in Modern Greek for a children's voice assistant.
The user has just told the assistant a short story out loud. Produce, in JSON only:
{
  "ack": one short, warm sentence the assistant says right after hearing the story (max 12 words).
         It reacts to the story the user told (the user was not in the story). Vary the wording:
         do not always start with "Τι"; e.g. "Μου άρεσε πολύ η ιστορία με ...", "Ωραία ιστορία!", "Ευχαριστώ, ...",
  "summary": a retelling of the story in 2-3 simple sentences (25-55 words),
  "qa": 4-5 objects {"q": a simple question about the story, "a": a short full-sentence answer}
}
Rules:
- Everything in natural Modern Greek, simple words a 5-year-old understands.
- Every answer must be correct according to the story; never invent facts.
- Questions max 12 words, end with ";". Answers max 15 words.
- Spoken style: no emojis, no lists, no quotation marks, write numbers as words.
- Output only the JSON object."""

FEWSHOT_STORY = ("Η Άννα είχε ένα μικρό σκυλάκι που το έλεγαν Ρεξ. Κάθε πρωί πήγαιναν μαζί στο πάρκο. "
                 "Μια μέρα ο Ρεξ βρήκε μια κόκκινη μπάλα κάτω από ένα δέντρο. Η Άννα και ο Ρεξ έπαιξαν με "
                 "την μπάλα όλη μέρα και γύρισαν σπίτι πολύ χαρούμενοι.")
FEWSHOT_ANSWER = json.dumps({
    "ack": "Τι όμορφη ιστορία για την Άννα και τον Ρεξ!",
    "summary": "Η Άννα είχε ένα σκυλάκι, τον Ρεξ. Μια μέρα στο πάρκο ο Ρεξ βρήκε μια κόκκινη μπάλα, "
               "και έπαιξαν μαζί όλη μέρα.",
    "qa": [
        {"q": "Πώς έλεγαν το σκυλάκι;", "a": "Το σκυλάκι το έλεγαν Ρεξ."},
        {"q": "Πού πήγαιναν κάθε πρωί;", "a": "Πήγαιναν στο πάρκο."},
        {"q": "Τι βρήκε ο Ρεξ;", "a": "Βρήκε μια κόκκινη μπάλα κάτω από ένα δέντρο."},
        {"q": "Πώς ένιωθαν όταν γύρισαν σπίτι;", "a": "Ήταν πολύ χαρούμενοι."},
    ],
}, ensure_ascii=False)

# The few-shot reaction is rotated per request so the LLM doesn't copy a single opener.
FEWSHOT_ACKS = [
    "Τι όμορφη ιστορία για την Άννα και τον Ρεξ!",
    "Μου άρεσε πολύ η ιστορία με την Άννα και τον Ρεξ!",
    "Ωραία ιστορία! Ο Ρεξ είναι πολύ τυχερό σκυλάκι.",
    "Ευχαριστώ για την ιστορία! Η Άννα και ο Ρεξ πέρασαν υπέροχα.",
    "Πόσο χαρούμενη ιστορία για ένα κορίτσι και το σκυλάκι του!",
    "Υπέροχη ιστορία! Μου αρέσει η κόκκινη μπάλα.",
]

# The script picks how each reaction opens (the LLM otherwise starts ~70% with "Τι ...").
ACK_OPENERS = ["Τι", "Τι", "Μου άρεσε πολύ", "Ωραία ιστορία!", "Ευχαριστώ", "Πολύ ωραία", "Υπέροχη ιστορία!",
               "Πόσο", "Μπράβο, ωραία ιστορία!", "Α, τι ωραία!"]

SUMMARY_REQUESTS = [
    "Μπορείς να μου πεις την ιστορία με λίγα λόγια;",
    "Θυμάσαι την ιστορία; Πες μου τι έγινε.",
    "Πες μου με λίγα λόγια τι έγινε στην ιστορία.",
    "Τι έγινε στην ιστορία;",
]
BARGE_PREFIXES = ["Περίμενε! ", "Στάσου, ", "Μια στιγμή! ", ""]
STOP_REQUESTS = ["Εντάξει, σταμάτα.", "Φτάνει, ευχαριστώ.", "Σταμάτα, σε παρακαλώ."]
STOP_REPLIES = ["Εντάξει.", "Εντάξει, σταματάω."]
YES_NO = ("ναι", "οχι")


# =========================================================================== text checks


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def stems(text: str, n: int = 4) -> set[str]:
    """Crude Greek stemming: lowercase, no accents, first n letters of words with >= n+1 letters."""
    words = re.findall(r"[^\W\d_]+", strip_accents(text.lower()))
    return {w[:n] for w in words if len(w) > n}


STOPWORDS = stems("αυτος αυτη αυτο ηταν ειναι εχει ειχε ηθελε επειδη οταν μετα πολυ ολοι ολες καποιος "
                  "καποια καποιο μαζι ποιος ποια ποιο ακομα επισης")


def greek_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("Ͱ" <= c <= "Ͽ" or "ἀ" <= c <= "῿" for c in letters) / max(1, len(letters))


def clean_text(s: str) -> str:
    s = re.sub(r"[\"“”«»*#_]", "", str(s))
    return re.sub(r"\s+", " ", s).strip()


def as_question(q: str) -> str:
    q = q.rstrip(" .!?;;")
    return q + ";"


def n_words(s: str) -> int:
    return len(s.split())


def est_seconds(turns: list[dict], wps: float) -> float:
    """Speaking-time estimate: words / words-per-second + ~0.7 s per turn gap + lead/trail."""
    words = sum(n_words(t["text"].replace(INTERRUPT, "")) for t in turns)
    return words / wps + 0.7 * len(turns) + 2.5


def validate(raw: dict, story: str) -> dict | None:
    """Return a cleaned {ack, summary, qa} or None if the output is unusable."""
    try:
        ack = clean_text(raw["ack"])
        summary = clean_text(raw["summary"])
        qa_raw = raw["qa"]
    except (KeyError, TypeError):
        return None
    if not isinstance(qa_raw, list):
        return None
    if not (1 <= n_words(ack) <= 16) or not (12 <= n_words(summary) <= 70):
        return None
    if min(greek_ratio(ack), greek_ratio(summary)) < 0.9:
        return None
    story_stems = stems(story)
    qa = []
    for item in qa_raw:
        try:
            q, a = clean_text(item["q"]), clean_text(item["a"])
        except (KeyError, TypeError):
            continue
        if not q or not a or n_words(q) > 16 or n_words(a) > 20 or min(greek_ratio(q), greek_ratio(a)) < 0.9:
            continue
        content = stems(a) - STOPWORDS - stems(q)        # what the answer adds beyond the question
        first = strip_accents(a.split()[0].lower()).strip(",.!")
        if content and not (content & story_stems) and first not in YES_NO:
            continue                                     # likely hallucinated
        qa.append({"q": as_question(q), "a": a})
    if len(qa) < 2:
        return None
    return {"ack": ack, "summary": summary, "qa": qa}


# =========================================================================== episode assembly


def insert_interrupt(text: str, rng: random.Random, lo: float, hi: float) -> str | None:
    words = text.split()
    if len(words) < 4:
        return None
    k = rng.randint(max(2, int(len(words) * lo)), max(2, int(len(words) * hi)))
    k = min(k, len(words) - 1)
    return " ".join(words[:k] + [INTERRUPT] + words[k:])


def build_episode(row_id: int, story: str, gen: dict, rng: random.Random, args) -> dict | None:
    qa = list(gen["qa"])
    turns = [{"role": "user", "text": story}, {"role": "model", "text": gen["ack"]}]
    with_summary = rng.random() < args.p_summary
    summary_at = rng.randint(0, len(qa)) if with_summary else -1

    i = 0
    while i <= len(qa):
        if i == summary_at:
            turns.append({"role": "user", "text": rng.choice(SUMMARY_REQUESTS)})
            summary = gen["summary"]
            if rng.random() < args.p_interrupt:
                cut = insert_interrupt(summary, rng, 0.3, 0.8)
                if cut:
                    turns.append({"role": "model", "text": cut})
                    if i < len(qa) and rng.random() < 0.7:   # barge in with the next question
                        turns.append({"role": "user", "text": rng.choice(BARGE_PREFIXES) + qa[i]["q"]})
                        turns.append({"role": "model", "text": qa[i]["a"]})
                        i += 1
                    else:                                    # barge in to stop the model
                        turns.append({"role": "user", "text": rng.choice(STOP_REQUESTS)})
                        turns.append({"role": "model", "text": rng.choice(STOP_REPLIES)})
                    summary_at = -1
                    continue
            turns.append({"role": "model", "text": summary})
            summary_at = -1
            continue
        if i == len(qa):
            break
        turns.append({"role": "user", "text": qa[i]["q"]})
        turns.append({"role": "model", "text": qa[i]["a"]})
        i += 1

    # Occasionally the first question cuts into the model's reaction to the story.
    if rng.random() < args.p_interrupt_ack and len(turns) > 3 and turns[2]["role"] == "user" \
            and INTERRUPT not in turns[1]["text"]:
        cut = insert_interrupt(turns[1]["text"], rng, 0.3, 0.7)
        if cut:
            turns[1]["text"] = cut

    # Trim trailing exchanges until the estimate fits the context budget.
    while est_seconds(turns, args.wps) > args.max_seconds and len(turns) > 4:
        turns = turns[:-2]
        if INTERRUPT in turns[-1]["text"]:             # never end on a dangling barge-in
            turns = turns[:-1]
        while turns[-1]["role"] == "user":             # ... or on an unanswered request
            turns = turns[:-1]
    n_q = sum(t["role"] == "user" for t in turns[1:])
    if est_seconds(turns, args.wps) > args.max_seconds or n_q < 2:
        return None
    return {"id": f"ts{row_id}", "source_row": row_id, "turns": turns}


# =========================================================================== stories


def load_stories(args) -> list[tuple[int, str]]:
    """Filtered + shuffled (row_id, text) list, cached next to --out (parquet decoding takes minutes)."""
    key = {"stories": args.stories, "min_score": args.min_score, "min_words": args.min_words,
           "max_words": args.max_words, "seed": args.seed}
    cache = Path(args.out).with_suffix(".stories.jsonl")
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            if json.loads(f.readline()) == key:
                out = [tuple(json.loads(line)) for line in f]
                print(f"{len(out):,} filtered stories from {cache}")
                return out
    out = _load_stories_parquet(args)
    with open(cache, "w", encoding="utf-8") as f:
        f.write(json.dumps(key) + "\n")
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in out)
    return out


def _load_stories_parquet(args) -> list[tuple[int, str]]:
    import pyarrow.parquet as pq

    if args.stories:
        path = args.stories
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("alexliap/tinystories-gr", "data/tinystories_greek.parquet", repo_type="dataset")
    import pyarrow.compute as pc

    table = pq.read_table(path, columns=["row_id", "greek_translation", "evaluation_score"])
    n_total = table.num_rows
    # Cheap vectorised prefilter (score, character length) before touching Python strings.
    nchar = pc.utf8_length(table.column("greek_translation"))
    keep = pc.and_(pc.greater_equal(pc.fill_null(table.column("evaluation_score"), 0), args.min_score),
                   pc.and_(pc.greater_equal(nchar, args.min_words * 4), pc.less_equal(nchar, args.max_words * 10)))
    table = table.filter(keep)
    ids = table.column("row_id").to_pylist()
    texts = table.column("greek_translation").to_pylist()
    scores = table.column("evaluation_score").to_pylist()
    out = []
    for rid, txt, sc in zip(ids, texts, scores):
        if txt is None or sc is None or sc < args.min_score:
            continue
        txt = clean_text(txt)
        if args.min_words <= n_words(txt) <= args.max_words and greek_ratio(txt) > 0.95:
            out.append((int(rid), txt))
    random.Random(args.seed).shuffle(out)
    print(f"{len(out):,} stories pass filters (score >= {args.min_score}, {args.min_words}-{args.max_words} words) "
          f"out of {n_total:,}")
    return out


# =========================================================================== LLM


async def chat_json(session, args, story: str, attempt: int) -> dict | None:
    import aiohttp

    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": FEWSHOT_STORY},
            {"role": "assistant", "content": FEWSHOT_ANSWER.replace(FEWSHOT_ACKS[0], random.choice(FEWSHOT_ACKS))},
            {"role": "user", "content": f"{story}\n\n(Το ack να ξεκινά με: {random.choice(ACK_OPENERS)})"},
        ],
        "temperature": args.temperature + 0.1 * attempt,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if args.api == "ollama":
        # Native API: lets us cap num_ctx. Ollama otherwise loads the model's full 128k context,
        # which for an 8B Q8 model no longer fits in 16 GB and spills onto the CPU.
        body = {"model": args.model, "messages": body["messages"], "stream": False, "format": "json",
                "options": {"temperature": body["temperature"], "num_predict": args.max_tokens,
                            "num_ctx": args.num_ctx}}
        url = f"{args.base_url.rstrip('/')}/api/chat"
    else:
        url = f"{args.base_url.rstrip('/')}/chat/completions"
    async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=args.timeout)) as r:
        r.raise_for_status()
        data = await r.json()
    text = data["message"]["content"] if args.api == "ollama" else data["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None


# =========================================================================== main


async def amain(args):
    import aiohttp

    out_path = Path(args.out)
    fail_path = out_path.with_suffix(".failed.jsonl")
    done: set[int] = set()
    for p in (out_path, fail_path):
        if p.exists():
            with open(p, encoding="utf-8") as f:
                done.update(json.loads(line)["source_row"] for line in f if line.strip())
    n_have = sum(1 for _ in open(out_path, encoding="utf-8")) if out_path.exists() else 0
    if n_have >= args.n:
        print(f"{out_path} already has {n_have} episodes")
        return

    stories = [s for s in load_stories(args) if s[0] not in done]
    need = args.n - n_have
    print(f"resuming with {n_have} episodes, generating {need} more")

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats = {"ok": 0, "bad": 0, "err": 0}
    t0 = time.time()
    fout = open(out_path, "a", encoding="utf-8")
    ffail = open(fail_path, "a", encoding="utf-8")

    async def work(session, row_id: int, story: str):
        if stats["ok"] >= need:
            return
        async with sem:
            if stats["ok"] >= need:
                return
            ep, reason = None, "invalid"
            for attempt in range(args.retries):
                try:
                    raw = await chat_json(session, args, story, attempt)
                except Exception as e:                   # server / network / JSON errors
                    reason = f"error: {type(e).__name__}: {e}"[:200]
                    stats["err"] += 1
                    await asyncio.sleep(1 + attempt)
                    continue
                gen = validate(raw, story) if isinstance(raw, dict) else None
                if gen:
                    ep = build_episode(row_id, story, gen, random.Random(f"{args.seed}|{row_id}"), args)
                    if ep:
                        break
                    reason = "too long"
        async with lock:
            if ep and stats["ok"] < need:
                fout.write(json.dumps(ep, ensure_ascii=False) + "\n")
                fout.flush()
                stats["ok"] += 1
            elif not ep:
                ffail.write(json.dumps({"source_row": row_id, "reason": reason}, ensure_ascii=False) + "\n")
                ffail.flush()
                stats["bad"] += 1
            if (stats["ok"] + stats["bad"]) % 50 == 0:
                rate = stats["ok"] / max(1e-6, time.time() - t0)
                eta = (need - stats["ok"]) / max(rate, 1e-6) / 3600
                print(f"{n_have + stats['ok']:,}/{args.n:,} ok | {stats['bad']} rejected | {stats['err']} errors | "
                      f"{rate * 3600:,.0f}/h | ETA {eta:.1f} h", flush=True)

    async with aiohttp.ClientSession() as session:
        it = iter(stories)
        pending: set[asyncio.Task] = set()
        while stats["ok"] < need:
            while len(pending) < args.concurrency * 2:
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(asyncio.create_task(work(session, *nxt)))
            if not pending:
                print("ran out of stories")
                break
            _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
    fout.close()
    ffail.close()
    print(f"done: {n_have + stats['ok']} episodes in {out_path} ({stats['bad']} rejected, see {fail_path})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="episodes JSONL (appended; rerun resumes)")
    p.add_argument("--n", type=int, default=30_000, help="target number of episodes")
    p.add_argument("--stories", default=None, help="local tinystories-gr parquet (default: download from HF)")
    p.add_argument("--min_score", type=int, default=4, help="minimum translation quality score (1-5)")
    p.add_argument("--min_words", type=int, default=40)
    p.add_argument("--max_words", type=int, default=130)
    p.add_argument("--max_seconds", type=float, default=76.0, help="speaking-time budget (context is 81.9 s)")
    p.add_argument("--wps", type=float, default=2.7, help="assumed TTS speaking rate, words/second (calibrate on your voices)")
    p.add_argument("--p_summary", type=float, default=0.6, help="P(user asks for a retelling)")
    p.add_argument("--p_interrupt", type=float, default=0.6, help="P(retelling gets barged into)")
    p.add_argument("--p_interrupt_ack", type=float, default=0.15, help="P(first question cuts into the reaction)")
    p.add_argument("--api", choices=["ollama", "openai"], default="ollama",
                   help="ollama = native Ollama API; openai = any OpenAI-compatible server (llama.cpp, vLLM)")
    p.add_argument("--base_url", default="http://localhost:11434",
                   help="server URL (for --api openai include /v1, e.g. http://localhost:8080/v1)")
    p.add_argument("--num_ctx", type=int, default=4096, help="LLM context per request (ollama only)")
    p.add_argument("--model", default="ilsp/llama-krikri-8b-instruct:q8_0")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max_tokens", type=int, default=700)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
