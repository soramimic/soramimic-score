"""Serve a built browser app on loopback with WebAssembly threads enabled."""

from argparse import ArgumentParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8314)
    args = parser.parse_args()
    if not (args.directory / "score.zip").is_file():
        parser.error("Pass the output directory of browser/build.py")
    with ThreadingHTTPServer(("127.0.0.1", args.port),
                             partial(Handler, directory=args.directory)) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
