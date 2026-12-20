"""Serve the five listening trials in a private GitHub Codespace. Python 3 only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import re

ROOT = Path(__file__).resolve().parent
PORT = 8070
FILES = {
    "index.html", "LISTENING.html", "REPORT.html", "REPORT.md",
    "scores/index.html", "scores/clips.csv", "scores/events.csv",
    "listening/ratings.csv", "E069/sensitivity.png", "E070/stage.png",
    "E069/summary.csv", "E070/summary.csv", "E070/paired.csv",
    *(f"{exp}/{name}" for exp in ("E069", "E070") for name in ("per_seed.csv", "run.json")),
    *(f"scores/{g}.png" for g in "ABD"),
    *(f"listening/{code}.flac" for code in ("A3", "B1", "B4", "D1", "D4")),
    "README.md", "LISTENING.md",
}
MIME = {
    ".html": "text/html; charset=utf-8", ".md": "text/markdown; charset=utf-8",
    ".png": "image/png", ".flac": "audio/flac", ".csv": "text/csv; charset=utf-8",
    ".json": "application/json",
}


class Player(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def serve(self, body):
        path = urlsplit(self.path).path.lstrip("/")
        if path in ("", "scores/"):
            path += "index.html"
        if path not in FILES:
            return self.send_error(404)
        file = ROOT / path
        if not file.is_file() or file.resolve() != file:
            return self.send_error(404)
        size = file.stat().st_size
        first, last = 0, size - 1
        # Media elements issue single byte ranges when seeking or resuming playback.
        part = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if part and any(part.groups()):
            start, end = part.groups()
            if start:
                first = int(start)
                if end:
                    last = min(last, int(end))
            else:
                first = max(0, size - int(end))
            if first > last:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", MIME[file.suffix])
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body:
            try:
                self.wfile.write(file.read_bytes()[first:last + 1])
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), Player) as server:
        print(f"E069 + E070 | http://127.0.0.1:{PORT} | Codespaces: Ports > {PORT} > Private > Open in Browser", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
