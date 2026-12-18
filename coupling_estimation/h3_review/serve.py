"""Local server for the H3 review page: serves this folder and writes every judgement to H3_judgements.csv.
Run: python3 serve.py, then open http://localhost:8771"""
import csv
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "H3_judgements.csv"
FIELDS = ["idx", "video_id", "sound_onset_hms", "sound_class", "matched_action", "label", "alt_action", "note"]


def load():
    if not OUT.exists():
        return {}
    return {int(r["idx"]): r for r in csv.DictReader(open(OUT))}


def save(rows):
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(rows):
            w.writerow({c: rows[k].get(c, "") for c in FIELDS})


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/items":
            items = json.load(open(HERE / "items.json"))
            done = load()
            for it in items:
                it["judgement"] = done.get(it["idx"])
                it["clip_ready"] = (HERE / it["clip"]).exists()
            return self._json(items)
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/judge":
            return self._json({"error": "not found"}, 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        items = {it["idx"]: it for it in json.load(open(HERE / "items.json"))}
        it = items[int(d["idx"])]
        rows = load()
        if d.get("label"):
            rows[it["idx"]] = dict(idx=it["idx"], video_id=it["video_id"], sound_onset_hms=it["sound_onset_hms"],
                                   sound_class=it["sound_class"], matched_action=it["matched_action"],
                                   label=d["label"], alt_action=d.get("alt", ""), note=d.get("note", ""))
        else:
            rows.pop(it["idx"], None)
        save(rows)
        return self._json({"ok": True, "n": len(rows)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8771))
    print(f"http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
