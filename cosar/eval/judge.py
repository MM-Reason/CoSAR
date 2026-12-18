"""LLM judge for open-ended external items (PhoStream), with the official prompt and scale of PhoStream
(run_stream_eval.py): an answer inside its time window gets an integer score 0-5 (times 20 in the headline); answers
outside the window score 0 without a judge call. Any OpenAI-compatible endpoint works (a local vLLM server or an API);
every row of a table must be judged by the same model, which is written into the summary.

JUDGE_BASE_URL=http://localhost:8000/v1 JUDGE_MODEL=Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 [JUDGE_API_KEY=...] \\
  python -m cosar.eval.judge runs/<run>/ext/phostream.jsonl
writes phostream.judged.jsonl (rows with judge_score) and phostream.judged.summary.json; reruns skip judged rows."""
import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..utils.io import read_jsonl, write_jsonl
from .external import get_adapter
from .external.phostream import timing_category

PROMPT = """You are an expert evaluator judging whether a model's answer provides a reasonable and factually plausible explanation that directly addresses the question, based on the reference answer.

Evaluation Guideline:
- Focus on whether the model gives a coherent reason that logically explains what the question asks.
- The answer does not need to reproduce all details from the reference.
- Penalize only if the explanation is factually wrong, meaningless, or irrelevant.

Scoring (integer 0-5):
- 5: fully accurate and complete.
- 4: correct and sufficient.
- 3: partially relevant.
- 2: tangential/speculative.
- 1: factually incorrect.
- 0: no attempt/off-topic.

Output format:
Return valid JSON with keys:
- "explanation"
- "score"

Question: {question}
Predicted Answer: {model_output}
Correct Answer: {reference_answer}"""
PLACEHOLDERS = {"", "silent", "<no_information>", "<silent>", "ok", "okay", "sure", "yes", "got it", "got it, i'll let you know"}


def call(base, key, model, content, retries=5, timeout=120):
    body = json.dumps(dict(model=model, messages=[{"role": "user", "content": content}], temperature=0,
                           max_tokens=256)).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key or 'none'}"})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001 (network errors are retried, then the row scores 0)
            err = e
            time.sleep(2 ** k)
    print(f"judge failed: {err}", flush=True)
    return ""


def parse_score(text):
    m = re.search(r'"score"\s*:\s*"?(\d)', text or "")
    if not m:
        m = re.search(r"\b([0-5])\b", text or "")
    return min(max(int(m.group(1)), 0), 5) if m else 0


def judge_row(row, base, key, model):
    cat = timing_category(row)
    pred = str(row.get("answer_pred", "")).strip()
    if cat != "valid" or pred.lower().strip(" .!") in PLACEHOLDERS:
        return dict(row, timing_category=cat, judge_score=0, judge_raw=None)
    raw = call(base, key, model, PROMPT.format(question=row.get("question", ""), model_output=pred,
                                               reference_answer=row.get("answer_true", "")))
    return dict(row, timing_category=cat, judge_score=parse_score(raw), judge_raw=raw[:500])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--benchmark", default="phostream")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    base = os.environ.get("JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    model = os.environ["JUDGE_MODEL"]
    src = Path(args.pred)
    out = src.with_name(src.stem + ".judged.jsonl")
    done = {r["item_id"] for r in read_jsonl(out)} if out.exists() else set()
    rows = [r for r in read_jsonl(src) if r["item_id"] not in done]
    print(f"{len(rows)} rows to judge ({len(done)} done), judge {model}", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(lambda x: judge_row(x, base, key, model), rows)):
            write_jsonl(out, [r], mode="a")
            if i % 200 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    summary = get_adapter(args.benchmark).aggregate(read_jsonl(out))
    summary["judge_model"] = model
    json.dump(summary, open(out.with_suffix(".summary.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
