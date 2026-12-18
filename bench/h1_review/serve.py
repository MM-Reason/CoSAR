"""Local server for the H1/H2 page (natural test items: label and evidence time) and the H5 page (paraphrases).
Judgements go to H1H2_judgements.csv and H5_judgements.csv in this folder after every click.
Run: python3 serve.py, then open http://localhost:8773 (H5: http://localhost:8773/h5.html)
The root serves index_v2.html (plain Chinese line, autoplay, H2 defaults to accurate); the first page is at /v1."""
import csv
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = {
    "h1": dict(items="items.json", out="H1H2_judgements.csv", keys=("h1", "h2", "note"),
               fields=["idx", "gid", "family", "batch", "h1", "h2", "note"]),
    "h5": dict(items="h5_items.json", out="H5_judgements.csv", keys=("verdict", "note"),
               fields=["idx", "family", "form", "gid", "verdict", "note"]),
}


def load(kind):
    f = HERE / KINDS[kind]["out"]
    return {int(r["idx"]): r for r in csv.DictReader(open(f))} if f.exists() else {}


def save(kind, rows):
    k = KINDS[kind]
    tmp = HERE / (k["out"] + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=k["fields"])
        w.writeheader()
        for i in sorted(rows):
            w.writerow({c: rows[i].get(c, "") for c in k["fields"]})
    tmp.replace(HERE / k["out"])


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
        if self.path in ("/", "/index.html"):
            self.path = "/index_v2.html"
        elif self.path == "/v1":
            self.path = "/index.html"
        kind = {"/api/items": "h1", "/api/h5": "h5"}.get(self.path)
        if kind:
            items = json.load(open(HERE / KINDS[kind]["items"]))
            done = load(kind)
            for it in items:
                it["judgement"] = done.get(it["idx"])
                if "clip" in it:
                    it["clip_ready"] = (HERE / it["clip"]).exists()
            return self._json(items)
        return super().do_GET()

    def do_POST(self):
        kind = {"/api/judge": "h1", "/api/h5": "h5"}.get(self.path)
        if not kind:
            return self._json({"error": "not found"}, 404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        items = {it["idx"]: it for it in json.load(open(HERE / KINDS[kind]["items"]))}
        it = items[int(d["idx"])]
        rows = load(kind)
        vals = {k: d.get(k, "") for k in KINDS[kind]["keys"]}
        if any(vals.values()):
            rows[it["idx"]] = dict({c: it.get(c, "") for c in KINDS[kind]["fields"]}, **vals)
        else:
            rows.pop(it["idx"], None)
        save(kind, rows)
        return self._json({"ok": True, "n": len(rows)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8773))
    print(f"http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
