"""Local server for the H6 participant page (standard library only). Serves <root>/page and appends every answer to
<root>/responses/<pid>.csv. The item order is a fixed shuffle per participant code; a restarted session continues
after the last saved answer.

python3 scripts/h6/serve_h6.py --root $R/h6 [--port 8780], then open http://localhost:8780 on the same machine."""
import argparse
import csv
import json
import random
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

FIELDS = ["pid", "uid", "practice", "answer", "t_rel", "shown_at", "forced", "stalls", "hidden", "wall_ms", "flag_audio",
          "flag_ambiguous"]
LOCK = threading.Lock()


class H(SimpleHTTPRequestHandler):
    root = None

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _done(self, pid):
        p = self.root / "responses" / f"{pid}.csv"
        return [r["uid"] for r in csv.DictReader(open(p))] if p.exists() else []

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/session":
            pid = parse_qs(u.query).get("pid", [""])[0]
            assign = json.load(open(self.root / "page" / "assignments.json"))
            if pid not in assign:
                return self._json({"error": "unknown"}, 404)
            a = assign[pid]
            items = json.load(open(self.root / "page" / "lists" / f"list{a['list']}.json"))
            random.Random(pid).shuffle(items)
            practice = json.load(open(self.root / "page" / "practice.json"))
            cfg_file = self.root / "page" / "config.json"
            cfg = json.load(open(cfg_file)) if cfg_file.exists() else {}
            return self._json(dict(pid=pid, list=a["list"], slot=a["slot"], items=items, practice=practice,
                                   pause_at_question=cfg.get("pause_at_question", True),
                                   done=self._done(pid), rt_done=(self.root / "responses" / f"{pid}_rt.json").exists()))
        if u.path.startswith("/api/"):
            return self._json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = self.root / "responses"
        out.mkdir(exist_ok=True)
        if self.path == "/api/rt":
            json.dump(d, open(out / f"{d['pid']}_rt.json", "w"))
            return self._json({"ok": True})
        if self.path == "/api/response":
            with LOCK:
                p = out / f"{d['pid']}.csv"
                if d["uid"] in self._done(d["pid"]):
                    return self._json({"ok": True, "duplicate": True})
                new = not p.exists()
                with open(p, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow({k: d.get(k, "") for k in FIELDS})
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()
    H.root = Path(args.root)
    print(f"http://localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), partial(H, directory=str(H.root / "page"))).serve_forever()


if __name__ == "__main__":
    main()
