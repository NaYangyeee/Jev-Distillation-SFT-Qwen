"""Run the JEV annotation workspace on this Windows or Python host."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Timer
from urllib.parse import parse_qs, urlsplit
import webbrowser

try:
    from store import BUILTIN_PATH, LABELS, RequestError, Store, parse_dataset, parse_json
except ModuleNotFoundError as error:
    raise SystemExit(
        f"缺少运行依赖 {error.name}。请执行 python -m pip install -r annotation_platform/requirements.txt"
    ) from error


HERE = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_BODY = 32 * 1024 * 1024


class AnnotationServer(ThreadingHTTPServer):
    def __init__(self, port, store, builtin_error):
        self.store = store
        self.builtin_error = builtin_error
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def respond(self, status, content, content_type, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
                         "form-action 'self'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(content)

    def json_response(self, value, status=200):
        self.respond(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def read_body(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError("请求必须使用 JSON。", 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise RequestError("导入请求为空或超过 32 MiB。", 413)
            value = parse_json(self.rfile.read(length).decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected JSON object")
            return value
        except RequestError:
            raise
        except (ValueError, RecursionError) as error:
            raise RequestError("请求中的 JSON 格式有误。") from error

    def token(self):
        authorization = self.headers.get("Authorization", "")
        return authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""

    def dispatch(self):
        try:
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            if host not in hosts or (origin is not None and origin != f"http://{host}"):
                raise RequestError("只接受本机页面发出的请求。", 403)
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query, keep_blank_values=True)
            if self.command == "GET":
                self.handle_get(parsed.path, query)
            else:
                self.handle_post(parsed.path)
        except (BrokenPipeError, ConnectionResetError):
            return
        except RequestError as error:
            self.json_response({"error": str(error)}, error.status)
        except Exception as error:
            # Avoid printing raw annotation text or teacher payloads in local logs.
            self.log_error("request failed (%s)", type(error).__name__)
            self.json_response({"error": "本地服务无法完成请求，请检查启动窗口和数据库。"}, 500)

    def handle_get(self, path, query):
        store = self.server.store
        if path in STATIC:
            filename, content_type = STATIC[path]
            self.respond(200, (HERE / "static" / filename).read_bytes(), content_type)
        elif path == "/api/bootstrap":
            self.json_response({"datasets": store.catalogs(), "labels": LABELS,
                                "guide_version": store.guide_version, "briefing": store.briefing,
                                "builtin_error": self.server.builtin_error})
        elif path == "/api/item":
            try:
                index = int(query["index"][0]) if "index" in query else None
            except ValueError as error:
                raise RequestError("样本位置不正确。") from error
            self.json_response(store.get_item(self.token(), index))
        elif path == "/api/export":
            review = query.get("review") == ["1"]
            report = store.export(self.token(), review)
            filename = "jev-review.jsonl" if review else "jev-blind.jsonl"
            self.respond(200, report.encode("utf-8"), "application/x-ndjson; charset=utf-8", filename)
        else:
            raise RequestError("这里没有对应的页面或接口。", 404)

    def handle_post(self, path):
        store = self.server.store
        if path == "/api/logout":
            store.logout(self.token())
            self.json_response({"ok": True})
            return
        body = self.read_body()
        if path == "/api/import":
            self.json_response(store.import_dataset(body.get("name"), body.get("content")))
        elif path == "/api/session":
            self.json_response(store.start_session(body.get("dataset"), body.get("annotator"), body.get("passphrase")))
        elif path == "/api/save":
            self.json_response(store.save(self.token(), body.get("index"), body.get("revision"),
                                          body.get("status"), body.get("decision")))
        else:
            raise RequestError("这里没有对应的页面或接口。", 404)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=HERE / "local" / "annotations.sqlite3")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-builtin", action="store_true", help="start with manual imports only")
    parser.add_argument("--check", metavar="PATH", type=Path, action="append",
                        help="validate input read-only and exit; repeat for multiple files")
    args = parser.parse_args()
    if args.check:
        try:
            for path in args.check:
                rows, duplicates = parse_dataset(path.name, path.read_text(encoding="utf-8-sig"))
                print(f"{path.name}: {len(rows)} valid, {duplicates} exact repeated inputs", flush=True)
        except (RequestError, OSError, UnicodeError) as error:
            parser.error(str(error))
        return

    store = Store(args.db)
    builtin_error = None
    if not args.no_builtin:
        try:
            store.import_dataset(BUILTIN_PATH.name, BUILTIN_PATH.read_text(encoding="utf-8-sig"), builtin=True)
        except (RequestError, OSError, UnicodeError):
            builtin_error = "无法读取默认交接包。请检查仓库文件，或手动导入待标注批次。"
            print(builtin_error, file=sys.stderr, flush=True)
    with AnnotationServer(args.port, store, builtin_error) as server:
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"JEV annotation: {address}\nSQLite: {args.db.resolve()}", flush=True)
        if not args.no_browser:
            timer = Timer(0.25, webbrowser.open, args=(address,))
            timer.daemon = True
            timer.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nJEV annotation stopped.", flush=True)


if __name__ == "__main__":
    main()
