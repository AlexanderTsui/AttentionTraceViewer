from __future__ import annotations

import argparse
import cgi
import io
import json
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .viewer import AttentionViewerDataset, build_attention_viewer_dataset, extract_attention_map

HTML_PATH = Path(__file__).resolve().parent / "resources" / "attention_viewer.html"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve an interactive attention trace viewer.")
    parser.add_argument(
        "--trace-path",
        type=str,
        action="append",
        default=[],
        help="Initial attention trace .pt path. Can be repeated.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser",
        default=False,
        action="store_true",
        help="Do not auto-open the browser.",
    )
    return parser.parse_args()


class ViewerStore:
    def __init__(self) -> None:
        self._datasets: dict[str, AttentionViewerDataset] = {}
        self._lock = threading.Lock()
        self._upload_dir = tempfile.TemporaryDirectory(prefix="attention_viewer_uploads_")
        self.upload_root = Path(self._upload_dir.name)

    def add_trace_path(
        self,
        trace_path: str | Path,
        *,
        label: Optional[str] = None,
    ) -> AttentionViewerDataset:
        dataset = build_attention_viewer_dataset(trace_path, label=label)
        with self._lock:
            dataset.dataset_id = self._make_unique_id(dataset.dataset_id)
            dataset.summary["dataset_id"] = dataset.dataset_id
            self._datasets[dataset.dataset_id] = dataset
        return dataset

    def save_upload_and_add(
        self,
        *,
        filename: str,
        content: bytes,
    ) -> AttentionViewerDataset:
        safe_name = Path(filename or "upload.pt").name
        with self._lock:
            index = len(self._datasets)
        destination = self.upload_root / f"{index:04d}_{safe_name}"
        destination.write_bytes(content)
        return self.add_trace_path(destination)

    def list_datasets(self) -> list[dict[str, object]]:
        with self._lock:
            return [dataset.index_entry() for dataset in self._datasets.values()]

    def get_dataset(self, dataset_id: str) -> AttentionViewerDataset:
        with self._lock:
            dataset = self._datasets.get(dataset_id)
        if dataset is None:
            raise KeyError(dataset_id)
        return dataset

    def _make_unique_id(self, candidate: str) -> str:
        if candidate not in self._datasets:
            return candidate
        suffix = 2
        while f"{candidate}-{suffix}" in self._datasets:
            suffix += 1
        return f"{candidate}-{suffix}"


class AttentionViewerHandler(BaseHTTPRequestHandler):
    server_version = "AttentionTraceViewer/0.1"

    @property
    def store(self) -> ViewerStore:
        return self.server.store  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._serve_html()
            return
        if parsed.path == "/api/datasets":
            self._send_json({"datasets": self.store.list_datasets()})
            return
        if parsed.path.startswith("/api/datasets/"):
            self._handle_dataset_get(parsed)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/upload":
            self._handle_upload()
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        message = format % args
        sys.stderr.write(
            f'{self.address_string()} - - [{self.log_date_time_string()}] {message}\n'
        )

    def _serve_html(self) -> None:
        if not HTML_PATH.is_file():
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                f"HTML asset not found: {HTML_PATH}",
            )
            return
        payload = HTML_PATH.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _handle_dataset_get(self, parsed) -> None:
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 3:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")
            return
        dataset_id = parts[2]
        try:
            dataset = self.store.get_dataset(dataset_id)
        except KeyError:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown dataset: {dataset_id}")
            return

        if len(parts) == 3:
            self._send_json({"dataset": dataset.summary})
            return
        if len(parts) == 4 and parts[3] == "attention":
            query = parse_qs(parsed.query)
            token_raw = query.get("token", [None])[0]
            layer_key = query.get("layer", [None])[0]
            if token_raw is None or layer_key is None:
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    "Expected token and layer query parameters.",
                )
                return
            try:
                attention = extract_attention_map(
                    dataset,
                    token_id=int(token_raw),
                    layer_key=str(layer_key),
                )
            except ValueError as error:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(error))
                return
            self._send_json(attention)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")

    def _handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type")
        if not content_type:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing Content-Type header.")
            return
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        form = cgi.FieldStorage(
            fp=io.BytesIO(body),
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": content_type,
                "CONTENT_LENGTH": str(content_length),
            },
        )
        file_items = form["files"] if "files" in form else []
        if not isinstance(file_items, list):
            file_items = [file_items]
        loaded: list[dict[str, object]] = []
        for item in file_items:
            if not getattr(item, "filename", None):
                continue
            content = item.file.read()
            try:
                dataset = self.store.save_upload_and_add(
                    filename=item.filename,
                    content=content,
                )
            except Exception as error:  # pragma: no cover
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    f"Failed to load {item.filename}: {error}",
                )
                return
            loaded.append(dataset.index_entry())
        if not loaded:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "No files were uploaded.")
            return
        self._send_json({"datasets": loaded}, status=HTTPStatus.CREATED)

    def _send_json(self, payload: object, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def main() -> None:
    args = _parse_args()
    store = ViewerStore()
    for trace_path in args.trace_path:
        dataset = store.add_trace_path(trace_path)
        print(f"Loaded {dataset.label} from {dataset.path}")

    server = ThreadingHTTPServer((args.host, int(args.port)), AttentionViewerHandler)
    server.store = store  # type: ignore[attr-defined]
    url = f"http://{args.host}:{args.port}/"
    print(f"Attention viewer listening at {url}")
    if not args.no_browser:
        threading.Timer(0.2, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down attention viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
