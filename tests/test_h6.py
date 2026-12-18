import csv
import json
import subprocess
import sys
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
H6 = CODE / "scripts" / "h6"


def build_root(tmp):
    (tmp / "page" / "lists").mkdir(parents=True)
    (tmp / "responses").mkdir()
    key = []
    for g, K in (("g1", 3), ("g2", 2)):
        for k in range(K):
            key.append(dict(uid=f"{g}{k}", gid=g, family="F1", k=k, timing="forward", tau_q=10.0, tau_ev=14.0, tau_arr=13.5,
                            answer_true="ABC"[k], onscreen=True, none_letter="D", lag=0.1, n_amb=2, class_heldout=False,
                            t_start=0.0, t_end=34.0, part="controlled", list=k % 2 + 1, video_id=g, n_options=4))
    key.append(dict(key[0], uid="n1", gid="n1", k=0, part="natural", list=1, video_id="n1", tau_ev=10.0))
    (tmp / "key.jsonl").write_text("\n".join(json.dumps(r) for r in key))
    json.dump({"P01": {"list": 1, "slot": 1}, "P02": {"list": 2, "slot": 1}}, open(tmp / "page" / "assignments.json", "w"))
    json.dump([{"uid": r["uid"], "clip": "", "t_q": 10.0, "duration": 34.0, "question": "q", "options": list("wxyz")}
               for r in key if r["list"] == 1], open(tmp / "page" / "lists" / "list1.json", "w"))
    json.dump([], open(tmp / "page" / "practice.json", "w"))
    return key


def write_resp(tmp, pid, rows):
    with open(tmp / "responses" / f"{pid}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pid", "uid", "practice", "answer", "t_rel", "shown_at", "forced", "stalls",
                                          "hidden", "wall_ms", "flag_audio", "flag_ambiguous"])
        w.writeheader()
        for uid, ans, t in rows:
            w.writerow(dict(pid=pid, uid=uid, practice="false", answer=ans, t_rel=t, shown_at=10.0, forced=0, stalls=0,
                            hidden=0, wall_ms=1, flag_audio=0, flag_ambiguous=0))
    json.dump({"pid": pid, "rts": [300] * 10}, open(tmp / "responses" / f"{pid}_rt.json", "w"))


def test_score_h6(tmp_path):
    build_root(tmp_path)
    # P01 (list 1): g1 k0 and k2, g2 k0, n1; P02 (list 2): g1 k1, g2 k1
    write_resp(tmp_path, "P01", [("g10", "A", 15.0), ("g12", "C", 15.0), ("g20", "A", 12.0), ("n1", "A", 11.0)])
    write_resp(tmp_path, "P02", [("g11", "B", 16.0), ("g21", "A", 15.0)])
    model = tmp_path / "m.jsonl"
    model.write_text("\n".join(json.dumps(dict(gid=g, k=k, timing="forward", answer_true="ABC"[k], answer_pred="ABC"[k],
                                               tau=14.0, tau_q=10.0, tau_ev=14.0)) for g, K in (("g1", 3), ("g2", 2))
                               for k in range(K)))
    subprocess.run([sys.executable, str(H6 / "score_h6.py"), "--root", str(tmp_path), "--model", f"m={model}",
                    "--boot", "50", "--out", str(tmp_path / "ret")], check=True)
    a = {(r["subject"], r["part"], r["timing"]): r for r in csv.DictReader(open(tmp_path / "ret" / "E19-a.csv"))}
    h = a[("human", "controlled", "all")]
    assert float(h["Acc"]) == 4 / 5 and float(h["GAcc"]) == 0.5 and float(h["PR"]) == 1 / 5
    assert abs(float(h["TWAq_rt"]) - float(h["TWAq"])) > 1e-3
    m = a[("m", "controlled", "all")]
    assert float(m["Acc"]) == 1.0 and float(m["GAcc"]) == 1.0 and float(m["TWAq"]) == 1.0
    assert a[("human", "natural", "all")]["n"] == "1"
    b = {r["pid"]: r for r in csv.DictReader(open(tmp_path / "ret" / "E19-b.csv"))}
    assert b["P01"]["rt_median_ms"] == "300" and b["P02"]["n"] == "2"
    c = [r for r in csv.DictReader(open(tmp_path / "ret" / "E19-c.csv")) if r["metric"] == "Acc" and r["part"] == "controlled"
         and r["timing"] == "all"]
    assert abs(float(c[0]["diff"]) + 0.2) < 1e-6


def test_serve_h6(tmp_path):
    sys.path.insert(0, str(H6))
    import serve_h6
    build_root(tmp_path)
    serve_h6.H.root = tmp_path
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(serve_h6.H, directory=str(tmp_path / "page")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        s = json.load(urllib.request.urlopen(base + "/api/session?pid=P01"))
        assert s["list"] == 1 and len(s["items"]) == 4 and s["done"] == [] and not s["rt_done"]
        body = json.dumps(dict(pid="P01", uid=s["items"][0]["uid"], practice=False, answer="B", t_rel=12.3, shown_at=10.0,
                               forced=0)).encode()
        for _ in range(2):
            urllib.request.urlopen(urllib.request.Request(base + "/api/response", data=body, method="POST"))
        s2 = json.load(urllib.request.urlopen(base + "/api/session?pid=P01"))
        assert s2["done"] == [s["items"][0]["uid"]] and [i["uid"] for i in s2["items"]] == [i["uid"] for i in s["items"]]
        assert len(list(csv.DictReader(open(tmp_path / "responses" / "P01.csv")))) == 1
    finally:
        srv.shutdown()
