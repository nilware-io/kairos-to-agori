"""
Serve the WASM demo.

    python web/serve.py                 # https://<this-host>:8443  (self-signed cert, made on first run)
    python web/serve.py --http --port 8080   # plain http: the mic only works on http://localhost

Browsers only allow the microphone on https or localhost, so for other machines use the
default https mode and accept the certificate warning once.
"""

import argparse
import http.server
import socket
import ssl
import subprocess
from functools import partial
from pathlib import Path

WWW = Path(__file__).resolve().parent / "www"
CERT_DIR = Path(__file__).resolve().parent / ".cert"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".wasm": "application/wasm", ".js": "text/javascript",
                      ".safetensors": "application/octet-stream", ".json": "application/json"}

    def end_headers(self):
        # big weight files: let the browser cache them (re-export -> hard reload)
        if self.path.startswith("/assets/"):
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-cache")
        # cross-origin isolation (enables SharedArrayBuffer / wasm threads later; harmless now)
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


def ensure_cert() -> tuple[Path, Path]:
    CERT_DIR.mkdir(exist_ok=True)
    crt, key = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if not crt.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
                        "-keyout", str(key), "-out", str(crt), "-subj", "/CN=kairos-lite"],
                       check=True, capture_output=True)
    return crt, key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8443)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--http", action="store_true", help="plain http (mic works only on localhost)")
    a = p.parse_args()
    if not (WWW / "pkg" / "kairos_wasm_bg.wasm").exists() or not (WWW / "assets" / "model.safetensors").exists():
        raise SystemExit("build first: web/build.sh")
    srv = http.server.ThreadingHTTPServer((a.bind, a.port), partial(Handler, directory=str(WWW)))
    scheme = "http"
    if not a.http:
        crt, key = ensure_cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        scheme = "https"
    host = socket.gethostname()
    print(f"serving {WWW}\n  {scheme}://localhost:{a.port}/\n  {scheme}://{host}:{a.port}/  (other machines)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
