from __future__ import annotations

import argparse
import json
import mimetypes
import os
from dataclasses import asdict, is_dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch

from nexus16.engine import Nexus16Engine
from nexus16.sources import SourceDocument, decode_uploaded_document, fetch_url, fetch_wikipedia
from nexus16.types import CycleMetrics, Fact, FormattedFact
from nexus16.utils import hash_embedding
from nexus16.validation import run_full_validation, run_smoke_validation


STATIC_DIR = Path(__file__).with_name("web_static")


def to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump())
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


class WebState:
    def __init__(self, engine: Nexus16Engine, *, artifacts_dir: str | Path = "artifacts/web"):
        self.engine = engine
        self.artifacts_dir = Path(artifacts_dir)

    def status(self) -> dict[str, Any]:
        facts = self.engine.store.list_facts()
        metrics = self.engine.store.list_metrics()
        return {
            "cycle": self.engine.cycle,
            "stored_facts": len(facts),
            "graph_facts": len(self.engine.factgraph.facts),
            "metrics": len(metrics),
            "google_api_key": bool(self.engine.ingestion._api_key()),
            "google_api_key_source": (
                "config" if self.engine.ingestion.google_api_key else self.engine.ingestion.google_api_key_env
            ),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "storage_path": str(self.engine.store.path),
            "ingestion_model": self.engine.config["ingestion"]["extraction_model"],
            "sleep": self.engine.sleep.config,
            "latest_metric": to_jsonable(metrics[-1]) if metrics else None,
        }

    def facts(self, *, limit: int = 1000) -> dict[str, Any]:
        facts = self.engine.store.list_facts()
        return {
            "total": len(facts),
            "facts": to_jsonable(facts[-limit:]),
        }

    def metrics(self) -> dict[str, Any]:
        metrics = self.engine.store.list_metrics()
        return {"total": len(metrics), "metrics": to_jsonable(metrics)}

    def ingest_text(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Text is required")
        domain = str(payload.get("domain") or "web")
        source = str(payload.get("source") or "web")
        metrics = self.engine.run_cycle(text, source=source, domain=domain)
        return {"metrics": to_jsonable(metrics), "status": self.status()}

    def source_preprocess(self, payload: dict[str, Any]) -> dict[str, Any]:
        document = self._source_from_payload(payload)
        preprocessed = self.engine.ingestion.preprocess_text(
            document.text,
            source=document.source,
            source_type=document.source_type,
            use_gemini=bool(payload.get("use_gemini", True)),
        )
        return {
            "source": to_jsonable(document),
            "preprocessed": to_jsonable(preprocessed),
            "stats": {
                "raw_chars": len(document.text),
                "relevant_chars": len(preprocessed.relevant_text),
                "used_gemini": bool(payload.get("use_gemini", True)),
            },
        }

    def source_ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        prepared = self.source_preprocess(payload)
        relevant_text = prepared["preprocessed"]["relevant_text"].strip()
        if not relevant_text:
            raise ValueError("Preprocessing produced no relevant text")
        domain = str(payload.get("domain") or prepared["source"]["source_type"])
        source = str(payload.get("source") or prepared["source"]["source"])
        metrics = self.engine.run_cycle(relevant_text, source=source, domain=domain)
        return {
            **prepared,
            "metrics": to_jsonable(metrics),
            "status": self.status(),
        }

    def add_manual_fact(self, payload: dict[str, Any]) -> dict[str, Any]:
        subject = str(payload.get("subject", "")).strip()
        relation = str(payload.get("relation", "")).strip()
        object_value = str(payload.get("object", "")).strip()
        if not subject or not relation or not object_value:
            raise ValueError("Subject, relation, and object are required")

        domain = str(payload.get("domain") or "manual")
        fact = Fact(
            subject=subject,
            relation=relation,
            object=object_value,
            confidence=float(payload.get("confidence") or 1.0),
            source=str(payload.get("source") or "web-manual"),
            kind=str(payload.get("kind") or "explicit"),
            metadata={"domain": domain},
        )
        self.engine.cycle += 1
        self.engine.factgraph.add_fact(fact)
        self.engine.store.upsert_fact(fact)
        embedding = hash_embedding(fact.as_sentence(), self.engine.hsm.d_model)
        self.engine.amm.write(embedding, force=True)

        formatted = FormattedFact(fact=fact, text=fact.as_sentence(), domain=domain)
        acquisition = self.engine.sleep.run_acquisition([formatted])
        consolidation = self.engine.sleep.run_consolidation()
        metrics = CycleMetrics(
            cycle=self.engine.cycle,
            ingested_facts=1,
            formatted_facts=1,
            extraction_enrichment=1.0,
            metadata={
                "manual": True,
                "acquisition": acquisition,
                "consolidation": consolidation,
            },
        )
        self.engine.store.insert_metrics(metrics)
        return {"fact": to_jsonable(fact), "metrics": to_jsonable(metrics), "status": self.status()}

    def delete_fact(self, payload: dict[str, Any]) -> dict[str, Any]:
        subject = str(payload.get("subject", "")).strip()
        relation = str(payload.get("relation", "")).strip()
        object_value = str(payload.get("object", "")).strip()
        if not subject or not relation or not object_value:
            raise ValueError("subject, relation, and object are required")
        count = self.engine.store.delete_fact(subject, relation, object_value)
        self._rebuild_factgraph()
        return {"deleted": count, "status": self.status()}

    def delete_facts(self, payload: dict[str, Any]) -> dict[str, Any]:
        domain = payload.get("domain") or None
        source = payload.get("source") or None
        count = self.engine.store.delete_facts_by(domain=domain, source=source)
        self._rebuild_factgraph()
        return {"deleted": count, "status": self.status()}

    def _rebuild_factgraph(self) -> None:
        self.engine.factgraph.rebuild_from_facts(self.engine.store.list_facts())

    def query(self, payload: dict[str, Any]) -> dict[str, Any]:
        query = str(payload.get("query", "")).strip()
        if not query:
            raise ValueError("Query is required")
        result = self.engine.query(query)
        return {"result": to_jsonable(result)}

    def validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        profile = str(payload.get("profile") or "smoke")
        if profile == "full":
            report = run_full_validation(
                self.artifacts_dir,
                config_path=None,
                include_gemini=bool(payload.get("include_gemini", False)),
            )
        else:
            report = run_smoke_validation(self.artifacts_dir)
        return {"report": to_jsonable(report)}

    def _source_from_payload(self, payload: dict[str, Any]) -> SourceDocument:
        mode = str(payload.get("mode") or "text")
        if mode == "text":
            text = str(payload.get("text") or "").strip()
            if not text:
                raise ValueError("Text source is required")
            return SourceDocument(
                text=text,
                source=str(payload.get("source") or "pasted-text"),
                source_type="text",
                title=str(payload.get("title") or "Pasted text"),
            )
        if mode == "url":
            return fetch_url(str(payload.get("url") or "").strip())
        if mode == "wiki":
            return fetch_wikipedia(str(payload.get("wiki") or payload.get("url") or "").strip())
        if mode == "upload":
            name = str(payload.get("file_name") or "upload.txt")
            content = str(payload.get("file_content_base64") or "")
            if not content:
                raise ValueError("Uploaded file content is required")
            return decode_uploaded_document(
                name,
                content,
                content_type=str(payload.get("content_type") or ""),
            )
        raise ValueError(f"Unsupported source mode: {mode}")


class NexusWebHandler(BaseHTTPRequestHandler):
    state: WebState

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                self._send_file(STATIC_DIR / "index.html")
            elif parsed.path.startswith("/static/"):
                self._send_file(STATIC_DIR / parsed.path.removeprefix("/static/"))
            elif parsed.path == "/api/status":
                self._send_json(self.state.status())
            elif parsed.path == "/api/facts":
                self._send_json(self.state.facts())
            elif parsed.path == "/api/metrics":
                self._send_json(self.state.metrics())
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            payload = self._read_json()
            routes = {
                "/api/ingest": self.state.ingest_text,
                "/api/sources/preprocess": self.state.source_preprocess,
                "/api/sources/ingest": self.state.source_ingest,
                "/api/facts": self.state.add_manual_fact,
                "/api/facts/delete": self.state.delete_fact,
                "/api/facts/delete-bulk": self.state.delete_facts,
                "/api/query": self.state.query,
                "/api/validate": self.state.validate,
            }
            handler = routes.get(parsed.path)
            if handler is None:
                self._send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            self._send_json(handler(payload))
        except ValueError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def _send_json(self, payload: Any, *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(to_jsonable(payload), indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message, "status": status.value}, status=status)

    def _send_file(self, path: Path) -> None:
        resolved = path.resolve()
        static_root = STATIC_DIR.resolve()
        if static_root not in resolved.parents and resolved != static_root:
            self._send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not resolved.is_file():
            self._send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        body = resolved.read_bytes()
        content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_web_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts/web",
) -> None:
    engine = Nexus16Engine.from_config(config)
    NexusWebHandler.state = WebState(engine, artifacts_dir=artifacts_dir)
    server = HTTPServer((host, port), NexusWebHandler)
    print(f"NEXUS-16 web UI running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus16-web")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", default=None)
    parser.add_argument("--artifacts-dir", default="artifacts/web")
    args = parser.parse_args(argv)
    run_web_server(
        host=args.host,
        port=args.port,
        config=args.config,
        artifacts_dir=args.artifacts_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
