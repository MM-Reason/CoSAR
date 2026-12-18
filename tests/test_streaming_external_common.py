import json

from cosar.baselines.streaming_external.common import (Request, audio_context_text, build_prompt, load_captions,
                                                       make_row, map_response_to_letter, process_requests,
                                                       read_requests)

OPTS = ["A. a dog barks", "B. a car passes", "C. someone laughs", "D. rain falls"]


def test_letter_variants():
    assert map_response_to_letter("B", OPTS) == "B"
    assert map_response_to_letter("The answer is (C).", OPTS) == "C"
    assert map_response_to_letter("(Video Time = 3s) Assistant: D. rain falls", OPTS) == "D"


def test_article_a_is_not_a_letter():
    assert map_response_to_letter("A car passes by the camera.", OPTS) == "B"


def test_letter_outside_option_range():
    assert map_response_to_letter("E", OPTS[:2]) == ""


def test_text_match_and_none():
    assert map_response_to_letter("someone is laughing loudly", OPTS) == "C"
    assert map_response_to_letter("", OPTS) == ""
    assert map_response_to_letter("zzz qqq", OPTS) == ""


def test_prompt_strips_prefix():
    p = build_prompt("What is heard?", OPTS)
    assert "A. a dog barks" in p and "A. A." not in p


def test_audio_context_respects_time():
    caps = [(0, 2, "dog"), (2, 4, "car"), (4, 6, "rain")]
    ctx = audio_context_text(caps, 4.0)
    assert "dog" in ctx and "car" in ctx and "rain" not in ctx
    assert audio_context_text(caps, 1.0) == ""


class FakeModel:
    def __init__(self):
        self.last_text = None
        self.seen = []

    def respond(self, req, captions):
        self.last_text = None
        self.seen.append((req.rid, captions))
        if req.rid == "r1":
            self.last_text = "B"
            return "B", req.tau_q_rel + 1.5
        return None, None


def _write_requests(p):
    rows = [dict(rid="r1", video="v1.mp4", clip_t0=10.0, tau_q=14.0, question="q?", options=OPTS, max_wait_s=8.0,
                 gid="g1", k=2, timing="late"),
            dict(rid="r2", video="v2.mp4", clip_t0=0.0, tau_q=5.0, question="q?", options=OPTS, max_wait_s=8.0)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_process_requests_rows_and_resume(tmp_path):
    req_p, out_p = tmp_path / "req.jsonl", tmp_path / "out.jsonl"
    _write_requests(req_p)
    m = FakeModel()
    assert process_requests(read_requests(req_p), out_p, m, "fake+none", "none") == 2
    rows = [json.loads(l) for l in out_p.read_text().splitlines()]
    r1, r2 = rows
    assert r1["gid"] == "g1" and r1["k"] == 2 and r1["timing"] == "late"
    assert r1["answer_pred"] == "B" and r1["tau"] == 15.5
    assert r1["method"] == "fake+none" and r1["tau_q"] == 14.0 and r1["responded"]
    assert r2["responded"] is False and r2["tau"] == 13.0 and r2["answer_pred"] == "A"
    assert process_requests(read_requests(req_p), out_p, m, "fake+none", "none") == 0
    assert len(out_p.read_text().splitlines()) == 2


def test_audio_caption_from_file_or_callable(tmp_path):
    req_p, out_p, cap_p = tmp_path / "req.jsonl", tmp_path / "out.jsonl", tmp_path / "cap.jsonl"
    _write_requests(req_p)
    cap_p.write_text(json.dumps({"rid": "r1", "windows": [{"t0": 0, "t1": 2, "text": "dog"}]}) + "\n")
    assert load_captions(cap_p, "r1") == [(0, 2, "dog")]
    assert load_captions(cap_p, "r2") is None
    m = FakeModel()
    process_requests(read_requests(req_p), out_p, m, "fake+audio_caption", "audio_caption",
                     captioner=lambda req: [(0, 2, "fallback")], captions_path=str(cap_p))
    assert m.seen[0][1] == [(0, 2, "dog")]
    assert m.seen[1][1] == [(0, 2, "fallback")]


def test_missing_captions_raise(tmp_path):
    req_p = tmp_path / "req.jsonl"
    _write_requests(req_p)
    import pytest
    with pytest.raises(RuntimeError):
        process_requests(read_requests(req_p), tmp_path / "o.jsonl", FakeModel(), "m", "audio_caption")


def test_make_row_fallback_uses_last_text():
    req = Request("r", "v", 0.0, 5.0, "q", OPTS, 8.0)
    row = make_row(req, "m", None, None, last_text="C")
    assert row["answer_pred"] == "C" and row["tau"] == 13.0
