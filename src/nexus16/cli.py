from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch

from nexus16.config import load_config
from nexus16.engine import Nexus16Engine
from nexus16.validation import run_full_validation, run_smoke_validation
from nexus16.web import run_web_server


def cmd_doctor(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    api_key_env = config["ingestion"].get("google_api_key_env", "GOOGLE_API_KEY")
    api_key_present = bool(config["ingestion"].get("google_api_key") or os.getenv(api_key_env))
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "google_api_key": api_key_present,
        "google_api_key_source": "config" if config["ingestion"].get("google_api_key") else api_key_env,
        "gemini_model": config["ingestion"]["extraction_model"],
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    engine = Nexus16Engine.from_config(args.config)
    text = Path(args.text_file).read_text(encoding="utf-8")
    metrics = engine.run_cycle(text, source=args.text_file, domain=args.domain)
    print(json.dumps(asdict(metrics), indent=2))
    if args.checkpoint:
        engine.save(args.checkpoint)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    engine = Nexus16Engine.from_config(args.config)
    result = engine.query(args.query)
    print(json.dumps(asdict(result), indent=2, default=str))
    return 0


def cmd_run_ci(args: argparse.Namespace) -> int:
    engine = Nexus16Engine.from_config(args.config)
    files = [Path(path) for path in args.text_files]
    reports = []
    for idx, path in enumerate(files, start=1):
        metrics = engine.run_cycle(path.read_text(encoding="utf-8"), source=str(path), domain=f"domain_{idx}")
        reports.append(asdict(metrics))
    run_dir = Path(args.artifacts_dir) / "runs" / args.run_id
    engine.write_run_summary(run_dir, {"cycles": reports})
    engine.save(run_dir / "checkpoint.pt")
    print(json.dumps({"run_dir": str(run_dir), "cycles": reports}, indent=2))
    return 0


def cmd_fetch_wiki(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for title in args.titles:
        encoded = urllib.parse.quote(title.replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
        request = urllib.request.Request(url, headers={"User-Agent": "nexus16-demo/0.1"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        text = payload.get("extract", "")
        if not text:
            raise RuntimeError(f"Wikipedia summary for {title!r} did not include an extract")
        path = out_dir / f"{encoded}.txt"
        path.write_text(text, encoding="utf-8")
        written.append(str(path))
    print(json.dumps({"written": written}, indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if args.profile == "smoke":
        report = run_smoke_validation(args.artifacts_dir)
    else:
        report = run_full_validation(
            args.artifacts_dir,
            config_path=args.config,
            include_gemini=not args.skip_gemini,
        )
    print(json.dumps(report, indent=2))
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    run_web_server(
        host=args.host,
        port=args.port,
        config=args.config,
        artifacts_dir=args.artifacts_dir,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexus16")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor")
    doctor.set_defaults(func=cmd_doctor)

    ingest = sub.add_parser("ingest")
    ingest.add_argument("--text-file", required=True)
    ingest.add_argument("--domain", default="default")
    ingest.add_argument("--checkpoint", default=None)
    ingest.set_defaults(func=cmd_ingest)

    query = sub.add_parser("query")
    query.add_argument("query")
    query.set_defaults(func=cmd_query)

    run_ci = sub.add_parser("run-ci")
    run_ci.add_argument("text_files", nargs="+")
    run_ci.add_argument("--run-id", default="manual")
    run_ci.add_argument("--artifacts-dir", default="artifacts")
    run_ci.set_defaults(func=cmd_run_ci)

    fetch_wiki = sub.add_parser("fetch-wiki")
    fetch_wiki.add_argument("titles", nargs="+")
    fetch_wiki.add_argument("--out-dir", default="data/fixtures/wiki")
    fetch_wiki.set_defaults(func=cmd_fetch_wiki)

    validate = sub.add_parser("validate")
    validate.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    validate.add_argument("--artifacts-dir", default="artifacts")
    validate.add_argument("--skip-gemini", action="store_true")
    validate.set_defaults(func=cmd_validate)

    web = sub.add_parser("web")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--artifacts-dir", default="artifacts/web")
    web.set_defaults(func=cmd_web)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
