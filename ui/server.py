"""Веб-сервер демо-стенда рекомендательной системы (только stdlib).

Запуск:
    .venv\\Scripts\\python.exe ui\\server.py --tag smoke
    .venv\\Scripts\\python.exe ui\\server.py --tag smoke --port 8080 --open

API:
    GET  /api/meta
    GET  /api/products?q=
    GET  /api/users?q=&limit=
    GET  /api/user/<id>
    POST /api/recommend   {items, user_id, algorithm, n}
    POST /api/compare     {items, user_id, n, algorithms}
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import mimetypes
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.config import REPORTS_DIR  # noqa: E402
from src.demo.bundle import DemoBundle, load_or_build  # noqa: E402
from src.demo.service import (  # noqa: E402
    ALGORITHMS,
    find_demo_user,
    lucky_users,
    recommend,
    sample_random,
    sample_users,
    search_products,
    user_preview,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
log = logging.getLogger("ui")

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
}


def json_safe(value):
    """Рекурсивно заменяет NaN/Infinity на None — иначе JSON невалиден для JS."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


class App:
    """Общее состояние: бандл и таблицы отчётов."""

    def __init__(self, bundle: DemoBundle, tag: str) -> None:
        self.bundle = bundle
        self.tag = tag
        self.tables = Path(REPORTS_DIR) / "tables"
        self._lock = threading.Lock()
        self._csv_cache: dict[str, tuple[float, pd.DataFrame]] = {}

    def _csv(self, name: str) -> pd.DataFrame:
        path = self.tables / name
        if not path.exists():
            return pd.DataFrame()
        mtime = path.stat().st_mtime
        cached = self._csv_cache.get(name)
        if cached and cached[0] == mtime:
            return cached[1]
        df = pd.read_csv(path)
        self._csv_cache[name] = (mtime, df)
        return df

    def meta(self) -> dict:
        bundle = self.bundle
        benchmark = self._csv(f"benchmark_{self.tag}.csv")
        explainers = self._csv(f"explainers_{self.tag}.csv")
        k_select = self._csv(f"k_selection_{self.tag}.csv")
        extra = self._csv(f"extra_metrics_{self.tag}.csv")
        cold = self._csv(f"cold_start_{self.tag}.csv")
        sparsity = self._csv(f"sparsity_{self.tag}.csv")
        stats = {**bundle.stats, "seed": int(bundle.cfg.seed)}
        return {
            "tag": self.tag,
            "stats": stats,
            "algorithms": ALGORITHMS,
            "departments": [
                {"id": int(k), "name": v} for k, v in sorted(bundle.department_names.items())
            ],
            "benchmark": benchmark.to_dict(orient="records"),
            "explainers": explainers.to_dict(orient="records"),
            "k_selection": k_select.to_dict(orient="records"),
            "extra": extra.to_dict(orient="records"),
            "cold_start": cold.to_dict(orient="records"),
            "sparsity": sparsity.to_dict(orient="records"),
        }

    def recommend(self, payload: dict) -> dict:
        with self._lock:
            result = recommend(
                self.bundle,
                payload.get("algorithm", "a3"),
                basket=payload.get("items") or [],
                user_id=payload.get("user_id"),
                n=payload.get("n"),
            )
        return result.as_dict()

    def compare(self, payload: dict) -> dict:
        algorithms = payload.get("algorithms") or [a["id"] for a in ALGORITHMS]
        out = []
        for alg in algorithms:
            try:
                result = self.recommend({**payload, "algorithm": alg})
                out.append(result)
            except Exception as exc:  # noqa: BLE001 - показываем ошибку по алгоритму
                out.append({"algorithm": alg, "error": str(exc)})
        return {"results": out}


class Handler(BaseHTTPRequestHandler):
    server_version = "RecSysDemo/1.0"
    app: App | None = None

    def log_message(self, fmt: str, *args) -> None:  # quieter access log
        log.debug("%s - %s", self.address_string(), fmt % args)

    # ---------- helpers ----------

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict | list, status: int = 200) -> None:
        body = json.dumps(json_safe(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status=status)

    def _static(self, rel: str) -> None:
        rel = rel.lstrip("/")
        if not rel:
            rel = "index.html"
        target = (STATIC_DIR / rel).resolve()
        if STATIC_DIR not in target.parents and target != STATIC_DIR:
            self._error(HTTPStatus.FORBIDDEN, "forbidden")
            return
        if not target.is_file():
            self._error(HTTPStatus.NOT_FOUND, f"not found: {rel}")
            return
        ctype = CONTENT_TYPES.get(target.suffix.lower())
        if ctype is None:
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, target.read_bytes(), ctype)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc

    # ---------- routing ----------

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if path == "/api/meta":
                self._json(self.app.meta())
            elif path == "/api/products":
                q = (query.get("q") or [""])[0]
                limit = int((query.get("limit") or ["20"])[0])
                self._json(search_products(self.app.bundle, q, limit=max(1, min(limit, 100))))
            elif path == "/api/users":
                q = (query.get("q") or [""])[0]
                limit = int((query.get("limit") or ["120"])[0])
                lucky_only = (query.get("lucky") or ["1"])[0] not in {"0", "false", ""}
                limit = max(1, min(limit, 500))
                if lucky_only:
                    self._json(lucky_users(self.app.bundle, limit=limit))
                else:
                    self._json(sample_users(self.app.bundle, limit=limit, query=q))
            elif path == "/api/lucky":
                algorithm = (query.get("algorithm") or ["a3"])[0]
                n = int((query.get("n") or ["10"])[0])
                self._json(find_demo_user(self.app.bundle, algorithm, n=max(1, min(n, 20))))
            elif path == "/api/random":
                n = int((query.get("n") or ["5"])[0])
                self._json(sample_random(self.app.bundle, n=max(1, min(n, 20))))
            elif path.startswith("/api/user/"):
                uid = int(path.rsplit("/", 1)[-1])
                self._json(user_preview(self.app.bundle, uid))
            elif path == "/api/health":
                self._json({"ok": True, "tag": self.app.tag, "uptime_s": None})
            elif path.startswith("/api/"):
                self._error(HTTPStatus.NOT_FOUND, f"unknown endpoint: {path}")
            else:
                self._static(path)
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.error("GET %s failed: %s", path, exc)
            log.debug(traceback.format_exc())
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:  # noqa: N802 - stdlib API
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._body()
            if path == "/api/recommend":
                self._json(self.app.recommend(body))
            elif path == "/api/compare":
                self._json(self.app.compare(body))
            else:
                self._error(HTTPStatus.NOT_FOUND, f"unknown endpoint: {path}")
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.error("POST %s failed: %s", path, exc)
            log.debug(traceback.format_exc())
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="UI-демо рекомендательной системы")
    p.add_argument("--tag", default="smoke", help="тег артефактов эксперимента")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rebuild", action="store_true", help="пересобрать демо-бандл")
    p.add_argument("--open", action="store_true", help="открыть браузер после старта")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log.info("loading demo bundle (tag=%s)", args.tag)
    started = time.perf_counter()
    bundle = load_or_build(args.tag, rebuild=args.rebuild)
    log.info("bundle ready in %.1fs", time.perf_counter() - started)

    Handler.app = App(bundle, args.tag)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    log.info("UI: %s", url)
    log.info("Ctrl+C для остановки")
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
