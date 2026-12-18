"""Step 3: paraphrase and back-check the template questions (v3).

For every distinct (question, options) pair, in both the past-tense form and the present-tense form used for forward and
real-time queries, a language model (GPT via an OpenAI-compatible endpoint) writes three paraphrases. A paraphrase is kept only if
(i) every quoted action name and the sound phrase appear verbatim, and (ii) a separate back-check call, which sees the
template and the paraphrase with the options, answers that both ask for the same information and that every option
answers both in the same way, and (iii) source questions keep a causal verb and order questions do not ask for a time
point (`lexical_ok`). At most two paraphrases are kept per form. Questions
with none accepted are generated once more without showing the options, since the generator otherwise tends to add option
content to generic questions (F8). Results are cached in out/paraphrase_cache.jsonl.

  python bench/step3_paraphrase.py --dir bench/out/v3_local
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
_ENV_FILE = os.environ.get("SAVR_ENV_FILE")
ENV = dict(l.strip().split("=", 1) for l in Path(_ENV_FILE).expanduser().read_text().splitlines()
           if "=" in l and not l.startswith("#")) if _ENV_FILE else {}
ENV.update({k: v for k, v in os.environ.items() if k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")})
if not {"OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"} <= set(ENV):
    raise SystemExit("set OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_MODEL, or SAVR_ENV_FILE=<file with these keys>")
CL = OpenAI(api_key=ENV["OPENAI_API_KEY"].strip('"'), base_url=ENV["OPENAI_BASE_URL"].strip('"'), timeout=90)
MODEL = ENV["OPENAI_MODEL"].strip('"')
GEN = """You rewrite questions about a first-person kitchen video with sound. For each item, write three paraphrases of the
question that ask for exactly the same information, keep the tense of the original, keep every phrase in double quotes
verbatim (with the quotes), keep the sound description verbatim, and remain answerable by exactly the listed options.
Vary the wording and sentence structure; do not add hints, do not mention the options.
Return JSON: {"items": [{"id": <id>, "paraphrases": [<str>, <str>, <str>]}, ...]}.
Items:
"""
GEN_NOOPT = """Write three paraphrases of the question below about a first-person kitchen video with sound. Ask for exactly the
same information, keep the tense, keep every phrase in double quotes and the sound description verbatim, and do not
mention any object, food, tool or action that is not already in the question.
Return JSON: {"items": [{"id": 0, "paraphrases": [<str>, <str>, <str>]}]}.
Question: """
CHK = """Template question: {q}
Candidate paraphrase: {p}
Answer options: {o}
Does the paraphrase ask for exactly the same information as the template, so that each option is a correct answer to the
paraphrase in exactly the situations where it is a correct answer to the template? Reply with one word: yes or no."""


def chat(msg, json_mode=False):
    for k in range(4):
        try:
            r = CL.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": msg}], temperature=0.7 if json_mode else 0,
                                           response_format={"type": "json_object"} if json_mode else None)
            return r.choices[0].message.content
        except Exception as e:
            time.sleep(2 + 4 * k)
            err = e
    raise err


def keep_verbatim(q, p):
    quoted = re.findall(r'"[^"]+"', q)
    return all(x in p for x in quoted)


CAUSAL = r"\b(produc|caus|creat|generat|ma[dk]e|come?s? from|came from|source|originat|responsible)"
VAGUE = r"\b(associat|relat|link|connect|correspond|accompan|heard)"


def lexical_ok(q, p):
    """Source questions (F1, F2) must keep a causal verb; vague relations such as 'associated with' change the meaning.
    Order questions (F3) must not ask for a time point ('at what time'), since the options are before, during or after."""
    if re.match(r"^Which (visible action|sound)", q):
        return bool(re.search(CAUSAL, p, re.I)) and not re.search(VAGUE, p, re.I)
    if re.match(r"^When (did|does) the", q):
        return not re.search(r"\bat what (time|point|moment)\b", p, re.I)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "bench/out/v3_local")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cache_f = a.dir / "paraphrase_cache.jsonl"
    cache = {}
    if cache_f.exists():
        for l in open(cache_f):
            r = json.loads(l)
            cache[(r["q"], tuple(r["o"]))] = r
    files = sorted(a.dir.glob("f*_groups_*.jsonl"))
    todo = []
    for f in files:
        for l in open(f):
            g = json.loads(l)
            for q, o in ((g["question"], g["options"]), (g["question_stream"], g["options_stream"])):
                if (q, tuple(o)) not in cache and (q, o) not in todo:
                    todo.append((q, o))
    print("to paraphrase", len(todo), flush=True)

    def gen(batch):
        items = "\n".join(json.dumps({"id": i, "question": q, "options": o}) for i, (q, o) in enumerate(batch))
        out = json.loads(chat(GEN + items, json_mode=True))["items"]
        res = []
        for it in out:
            q, o = batch[int(it["id"])]
            res.append((q, o, [p.strip() for p in it["paraphrases"]]))
        return res

    def check(args):
        q, o, ps = args
        kept, log = [], []
        for p in ps:
            ok_v = keep_verbatim(q, p) and p != q
            ok_m = ok_v and chat(CHK.format(q=q, p=p, o="; ".join(o))).strip().lower().startswith("yes")
            log.append(dict(p=p, verbatim=ok_v, same=ok_m))
            if ok_m and len(kept) < 2:
                kept.append(p)
        return dict(q=q, o=list(o), kept=kept, log=log)

    retry = [(r["q"], r["o"]) for r in cache.values() if not accepted(r) and not r.get("retried")]
    if retry:
        print("retry without options", len(retry), flush=True)

        def regen(qo):
            q, o = qo
            out = json.loads(chat(GEN_NOOPT + json.dumps({"id": 0, "question": q}), json_mode=True))["items"][0]
            r = check((q, o, [p.strip() for p in out["paraphrases"]]))
            old = cache[(q, tuple(o))]
            return dict(q=q, o=list(o), kept=r["kept"], log=old["log"] + r["log"], retried=True)

        with ThreadPoolExecutor(a.workers) as ex, open(cache_f, "a") as fc:
            for r in ex.map(regen, retry):
                cache[(r["q"], tuple(r["o"]))] = r
                fc.write(json.dumps(r) + "\n")

    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    with ThreadPoolExecutor(a.workers) as ex, open(cache_f, "a") as fc:
        for res in ex.map(gen, batches):
            for r in ex.map(check, res):
                cache[(r["q"], tuple(r["o"]))] = r
                fc.write(json.dumps(r) + "\n")
            fc.flush()
            print("done", len(cache), flush=True)
    n_in = n_kept = 0
    for f in files:
        gs = [json.loads(l) for l in open(f)]
        for g in gs:
            g["paraphrases"] = accepted(cache.get((g["question"], tuple(g["options"]))))
            g["paraphrases_stream"] = accepted(cache.get((g["question_stream"], tuple(g["options_stream"]))))
        with open(f, "w") as fo:
            for g in gs:
                fo.write(json.dumps(g) + "\n")
    n_lex = 0
    for r in cache.values():
        n_in += len(r["log"])
        n_kept += sum(x["same"] for x in r["log"])
        n_lex += sum(x["same"] and lexical_ok(r["q"], x["p"]) for x in r["log"])
    print(f"paraphrases passing the back-check: {n_kept}/{n_in}; also passing the lexical rule: {n_lex}/{n_in}")


def accepted(r):
    if not r:
        return []
    quoted = set(re.findall(r'"[^"]+"', r["q"]))
    unquote = lambda p: re.sub(r'"([^"]+)"', lambda m: m.group(0) if m.group(0) in quoted else m.group(1), p)
    ps = [unquote(x["p"]) for x in r["log"] if x["same"] and lexical_ok(r["q"], x["p"])]
    return [p for p in dict.fromkeys(ps) if p.lower() != r["q"].lower()][:2]


if __name__ == "__main__":
    main()
