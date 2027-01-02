"""Standard-library HTTP server for the AION application.

Zero dependencies. Serves the static frontend and a JSON API backed by
:mod:`aion.app.api`. Routing is a table, not a chain: adding a capability is one
entry in ``POST_ROUTES``. The API holds the logic; this module only parses,
dispatches, and maps exceptions to status codes.
"""

from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from aion.chat.sessions import SessionNotFound
from aion.chat.telemetry import classify_request_source
from aion.datasets.store import DatasetExists, DatasetNotFound
from aion.engine.store import AionModelNotFound
from aion.gpt.store import GPTNotFound
from aion.workspace.store import ProjectExists, ProjectNotFound
from aion.tokenizers.store import TokenizerNotFound
from aion.embeddings.store import EmbeddingNotFound
from . import api, runtime

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 8 * 1024 * 1024

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


# ── POST route table: path -> (body -> dict) ──────────────────────────────────
POST_ROUTES = {
    # scratch labs
    "/api/tokenize": lambda b: api.tokenize_report(
        b["text"], form=b.get("form", "NFKC"),
        casefold=bool(b.get("casefold", True)), accents=bool(b.get("accents", True))),
    "/api/vocabulary": lambda b: api.vocabulary_report(
        b.get("corpus", []), min_freq=int(b.get("min_freq", 1)),
        max_size=(int(b["max_size"]) if b.get("max_size") not in (None, "") else None),
        probe=b.get("probe")),
    # projects
    "/api/projects/list": lambda b: api.list_projects(),
    "/api/projects/create": lambda b: api.create_project(
        b.get("name", ""), description=b.get("description", ""),
        language=b.get("language", ""), tags=b.get("tags")),
    "/api/projects/get": lambda b: api.get_project(b["id"]),
    "/api/projects/update": lambda b: api.update_project(b["id"], b.get("fields", {})),
    "/api/projects/archive": lambda b: api.archive_project(b["id"]),
    # datasets
    "/api/datasets/list": lambda b: api.list_datasets(b["project_id"]),
    "/api/datasets/create": lambda b: api.create_dataset(
        b["project_id"], b.get("name", ""), description=b.get("description", ""),
        source=b.get("source", ""), language=b.get("language", "")),
    "/api/datasets/get": lambda b: api.get_dataset(b["project_id"], b["dataset_id"]),
    "/api/datasets/delete": lambda b: api.delete_dataset(b["project_id"], b["dataset_id"]),
    "/api/datasets/import_text": lambda b: api.import_text(
        b["project_id"], b["dataset_id"], b.get("text", ""), split=b.get("split", "one")),
    "/api/datasets/analyze": lambda b: api.analyze_dataset(b["project_id"], b["dataset_id"]),
    "/api/datasets/search": lambda b: api.search_documents(
        b["project_id"], b["dataset_id"], b.get("query", ""),
        regex=b.get("regex", False), case_sensitive=b.get("case_sensitive", False)),
    # documents
    "/api/documents/get": lambda b: api.get_document(b["project_id"], b["dataset_id"], b["doc_id"]),
    "/api/documents/edit": lambda b: api.edit_document(
        b["project_id"], b["dataset_id"], b["doc_id"], b.get("text", "")),
    "/api/documents/delete": lambda b: api.delete_document(b["project_id"], b["dataset_id"], b["doc_id"]),
    # jobs
    "/api/jobs/list": lambda b: api.list_jobs(b["project_id"]),
    "/api/jobs/get": lambda b: api.get_job(b["project_id"], b["job_id"]),
    # tokenizers
    "/api/tokenizers/train": lambda b: api.train_tokenizer(
        b["project_id"], b["dataset_id"], b.get("name", ""),
        vocab_size=int(b.get("vocab_size", 1000)),
        description=b.get("description", "")),
    "/api/tokenizers/list": lambda b: api.list_tokenizers(b["project_id"]),
    "/api/tokenizers/get": lambda b: api.get_tokenizer(b["project_id"], b["tokenizer_id"]),
    "/api/tokenizers/delete": lambda b: api.delete_tokenizer(b["project_id"], b["tokenizer_id"]),
    "/api/tokenizers/set_default": lambda b: api.set_default_tokenizer(b["project_id"], b["tokenizer_id"]),
    "/api/tokenizers/encode": lambda b: api.encode_with_tokenizer(
        b["project_id"], b["tokenizer_id"], b.get("text", "")),
    # embeddings
    "/api/embeddings/train": lambda b: api.train_embedding(
        b["project_id"], b["dataset_id"], b.get("name", ""),
        tokenizer_id=b.get("tokenizer_id"),
        dims=int(b.get("dims", 64)),
        epochs=int(b.get("epochs", 5)),
        window=int(b.get("window", 2)),
        neg_samples=int(b.get("neg_samples", 5)),
        seed=int(b.get("seed", 42)),
        lr=float(b.get("lr", 0.025)),
        description=b.get("description", "")),
    "/api/embeddings/list": lambda b: api.list_embeddings(b["project_id"]),
    "/api/embeddings/get": lambda b: api.get_embedding(b["project_id"], b["embedding_id"]),
    "/api/embeddings/delete": lambda b: api.delete_embedding(b["project_id"], b["embedding_id"]),
    "/api/embeddings/set_default": lambda b: api.set_default_embedding(b["project_id"], b["embedding_id"]),
    "/api/embeddings/query": lambda b: api.query_embedding(
        b["project_id"], b["embedding_id"], b.get("text", ""),
        n=int(b.get("n", 10))),
    "/api/embeddings/pca": lambda b: api.project_embedding_pca(
        b["project_id"], b["embedding_id"], n=int(b.get("n", 200))),
    # models (unified aion-lm-v1 + gpt-v1)
    "/api/models/list": lambda b: api.list_models(b["project_id"]),
    "/api/models/get": lambda b: api.get_model(b["project_id"], b["model_id"]),
    "/api/models/delete": lambda b: api.delete_model(b["project_id"], b["model_id"]),
    # chat sessions & inference
    "/api/chat/sessions/list": lambda b: api.list_sessions(b["project_id"]),
    "/api/chat/sessions/create": lambda b: api.create_session(
        b["project_id"],
        title=b.get("title", "New chat"),
        model_id=b.get("model_id", ""),
        system_prompt=b.get("system_prompt"),
    ),
    "/api/chat/sessions/get": lambda b: api.get_session(b["project_id"], b["session_id"]),
    "/api/chat/sessions/update": lambda b: api.update_session(
        b["project_id"], b["session_id"],
        title=b.get("title"),
        model_id=b.get("model_id"),
        system_prompt=b.get("system_prompt"),
    ),
    "/api/chat/sessions/delete": lambda b: api.delete_session(b["project_id"], b["session_id"]),
    "/api/chat/sessions/clear": lambda b: api.clear_session(b["project_id"], b["session_id"]),
    "/api/chat/feedback": lambda b: api.set_message_feedback(
        b["project_id"], b["session_id"], b["message_index"], b.get("rating"),
        ideal_reply=b.get("ideal_reply"),
    ),
    "/api/chat/flywheel/export": lambda b: api.export_flywheel(b["project_id"]),
    # discussion telemetry & training-gap review (Research OS only; 403 in --public mode)
    "/api/telemetry/summary": lambda b: api.telemetry_summary(b["project_id"]),
    "/api/telemetry/sessions": lambda b: api.telemetry_sessions(
        b["project_id"], limit=b.get("limit", 50), source=b.get("source"),
    ),
    "/api/telemetry/list": lambda b: api.telemetry_list(
        b["project_id"],
        limit=b.get("limit", 200),
        source=b.get("source"),
        surface=b.get("surface"),
        session_id=b.get("session_id"),
        only_flagged=b.get("only_flagged", False),
        review_status=b.get("review_status"),
    ),
    "/api/telemetry/review": lambda b: api.telemetry_review(
        b["project_id"],
        b["record_id"],
        status=b["status"],
        ideal_reply=b.get("ideal_reply"),
        notes=b.get("notes"),
    ),
    "/api/chat/tools": lambda b: api.list_tools(b["project_id"]),
    "/api/chat/complete": lambda b: api.chat_complete(
        b["project_id"], b["session_id"], b["model_id"], b.get("message", ""),
        temperature=b.get("temperature", 0.7),
        top_p=b.get("top_p", 0.9),
        top_k=b.get("top_k", 40),
        repetition_penalty=b.get("repetition_penalty", 1.12),
        max_new_tokens=b.get("max_new_tokens", 256),
        strategy=b.get("strategy"),
        system_prompt=b.get("system_prompt"),
        use_rag=b.get("use_rag", False),
        use_tools=b.get("use_tools", False),
        enable_thinking=b.get("enable_thinking", False),
        seed=b.get("seed"),
    ),
    "/api/chat/stop": lambda b: api.stop_generation(b.get("request_id", "")),
    # evaluation lab
    "/api/eval/run": lambda b: api.evaluate_model(
        b["project_id"], b["model_id"], b["dataset_id"],
        max_chunks=b.get("max_chunks", 32),
        sample_prompts=b.get("sample_prompts"),
    ),
    "/api/eval/list": lambda b: api.list_evaluations(b["project_id"]),
    "/api/eval/compare": lambda b: api.compare_models(
        b["project_id"], b["model_a_id"], b["model_b_id"], b.get("prompt", ""),
        system_prompt=b.get("system_prompt"),
        max_new_tokens=b.get("max_new_tokens", 128),
        temperature=b.get("temperature", 0.0),
    ),
}


class AionHandler(BaseHTTPRequestHandler):
    server_version = "AION/0.1"

    def _is_public_only(self) -> bool:
        return bool(getattr(self.server, "public_only", False))

    def _public_project_id(self) -> str:
        return str(getattr(self.server, "public_project", "aion-01"))

    def _request_source_meta(self) -> tuple[str, str, str]:
        client_ip = str(self.client_address[0]) if self.client_address else ""
        host = str(self.headers.get("Host") or "")
        xff = str(self.headers.get("X-Forwarded-For") or "")
        cf_ip = str(self.headers.get("CF-Connecting-IP") or "")
        source, client_hash = classify_request_source(
            client_ip=client_ip, host_header=host, forwarded_for=xff, cf_ip=cf_ip
        )
        return source, client_hash, host

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/chat", "/chat/"):
            self._serve_file(STATIC_DIR / "public.html")
        elif path in ("/", "/index.html"):
            target = "public.html" if self._is_public_only() else "index.html"
            self._serve_file(STATIC_DIR / target)
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
        elif path == "/api/health":
            self._send_json(200, {
                "status": "ok",
                "version": api.labs_registry()["version"],
                "mode": "public" if self._is_public_only() else "research",
            })
        elif path == "/api/public/models":
            self._handle_public_models()
        elif path == "/api/labs":
            if self._is_public_only():
                self._send_json(403, {"error": "disabled in public mode"})
                return
            self._send_json(200, api.labs_registry())
        else:
            self._send_json(404, {"error": f"no such resource: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/public/chat/stream":
            self._handle_public_chat_stream()
            return
        if path == "/api/public/chat/stop":
            try:
                body = self._read_json()
                self._send_json(200, api.stop_generation(body.get("request_id", "")))
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/public/chat/feedback":
            try:
                body = self._read_json()
                project = self._resolve_public_project()
                res = api.public_record_feedback(
                    project, str(body.get("record_id") or ""), body.get("rating")
                )
                self._send_json(200, res)
            except (ProjectNotFound, KeyError) as exc:
                self._send_json(404, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if self._is_public_only():
            self._send_json(403, {"error": "disabled in public mode"})
            return
        if path == "/api/chat/stream":
            self._handle_chat_stream()
            return
        handler = POST_ROUTES.get(path)
        if handler is None:
            self._send_json(404, {"error": f"no such endpoint: {path}"})
            return
        try:
            result = handler(self._read_json())
        except (
            ProjectNotFound, DatasetNotFound, TokenizerNotFound, EmbeddingNotFound,
            SessionNotFound, AionModelNotFound, GPTNotFound, KeyError,
        ) as exc:
            self._send_json(404, {"error": str(exc)})
        except (ProjectExists, DatasetExists) as exc:
            self._send_json(409, {"error": str(exc)})
        except (ValueError, TypeError, IndexError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - never leak a stack trace
            self._send_json(500, {"error": f"internal error: {exc}"})
        else:
            self._send_json(200, result)

    def _handle_chat_stream(self) -> None:
        """Stream live chat tokens over Server-Sent Events (SSE)."""
        import uuid
        try:
            body = self._read_json()
            project_id = body["project_id"]
            session_id = body["session_id"]
            model_id = body["model_id"]
            message = body.get("message", "")
            if not isinstance(message, str) or not message.strip():
                raise ValueError("message must be a non-empty string")
            project = api._store().open(project_id)
            # Validate session + model exist before sending 200 SSE headers
            api._conv_store(project).get(session_id)
            runtime.open_model_manifest(project, model_id)
        except (
            ProjectNotFound, SessionNotFound, AionModelNotFound,
            GPTNotFound, TokenizerNotFound, KeyError,
        ) as exc:
            self._send_json(404, {"error": str(exc)})
            return
        except (ValueError, TypeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        req_id = str(body.get("request_id") or uuid.uuid4().hex[:10])
        cancel_ev = runtime.register_cancel_token(req_id)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event: str, payload: dict) -> None:
            chunk = (
                f"event: {event}\n"
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            ).encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()

        source, client_hash, req_host = self._request_source_meta()
        try:
            runtime.run_chat_turn(
                project,
                session_id=session_id,
                model_id=model_id,
                user_message=message,
                emit=emit,
                cancel_event=cancel_ev,
                temperature=float(body.get("temperature", 0.5)),
                top_p=float(body.get("top_p", 0.9)),
                top_k=int(body.get("top_k", 40)),
                repetition_penalty=float(body.get("repetition_penalty", 1.15)),
                max_new_tokens=int(body.get("max_new_tokens", 256)),
                strategy=body.get("strategy"),
                system_prompt=body.get("system_prompt"),
                use_rag=bool(body.get("use_rag", False)),
                use_tools=bool(body.get("use_tools", False)),
                enable_thinking=bool(body.get("enable_thinking", False)),
                seed=int(body["seed"]) if body.get("seed") is not None else None,
                request_id=req_id,
                source=source,
                client_hash=client_hash,
                host=req_host,
            )
        except Exception as exc:  # noqa: BLE001
            emit("error", {"error": str(exc)})
        finally:
            runtime.release_cancel_token(req_id)

    def _resolve_public_project(self):
        store = api._store()
        preferred = self._public_project_id()
        try:
            return store.open(preferred)
        except ProjectNotFound:
            projs = store.list()
            for p in projs:
                if runtime.list_public_models(p):
                    return p
            if projs:
                return projs[0]
            raise

    def _handle_public_models(self) -> None:
        try:
            project = self._resolve_public_project()
            models = runtime.list_public_models(project)
        except ProjectNotFound:
            models = []
        self._send_json(200, {
            "default_model_id": models[0]["id"] if models else None,
            "models": models,
        })

    def _handle_public_chat_stream(self) -> None:
        """Stateless SSE chat stream for the minimalistic public/investor UI."""
        import uuid
        try:
            body = self._read_json()
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
            project = self._resolve_public_project()
            if not runtime.list_public_models(project):
                raise AionModelNotFound("No trained AION models are available.")
        except (ProjectNotFound, AionModelNotFound, GPTNotFound, TokenizerNotFound) as exc:
            self._send_json(404, {"error": str(exc)})
            return
        except (ValueError, TypeError) as exc:
            self._send_json(400, {"error": str(exc)})
            return

        req_id = str(body.get("request_id") or uuid.uuid4().hex[:10])
        cancel_ev = runtime.register_cancel_token(req_id)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event: str, payload: dict) -> None:
            chunk = (
                f"event: {event}\n"
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            ).encode("utf-8")
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()

        source, client_hash, req_host = self._request_source_meta()
        try:
            runtime.stream_public_chat(
                project,
                model_id=body.get("model_id"),
                messages=messages,
                emit=emit,
                cancel_event=cancel_ev,
                temperature=float(body.get("temperature", 0.3)),
                max_new_tokens=int(body.get("max_new_tokens", 224)),
                request_id=req_id,
                session_id=body.get("session_id"),
                source=source,
                client_hash=client_hash,
                host=req_host,
            )
        except Exception as exc:  # noqa: BLE001
            emit("error", {"error": str(exc)})
        finally:
            runtime.release_cancel_token(req_id)

    # ── helpers ────────────────────────────────────────────────────────────────
    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, relative: str) -> None:
        target = (STATIC_DIR / relative).resolve()
        if STATIC_DIR not in target.parents or not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        self._serve_file(target)

    def _serve_file(self, target: Path) -> None:
        if not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        return


def build_server(
    host: str = "127.0.0.1",
    port: int = 7071,
    *,
    public_only: bool = False,
    public_project: str = "aion-01",
) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), AionHandler)
    httpd.public_only = public_only        # type: ignore[attr-defined]
    httpd.public_project = public_project  # type: ignore[attr-defined]
    return httpd


def serve(
    host: str = "127.0.0.1",
    port: int = 7071,
    *,
    public_only: bool = False,
    public_project: str = "aion-01",
) -> None:
    httpd = build_server(host, port, public_only=public_only, public_project=public_project)
    base = f"http://{host}:{httpd.server_address[1]}"
    if public_only:
        print(f"AION Public Showcase running at {base}/  (internal lab APIs locked)")
    else:
        print(f"AION Research OS running at {base}/")
        print(f"AION Public Showcase running at {base}/chat")
    print("Open it in a browser. Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping AION.")
    finally:
        httpd.server_close()
