from __future__ import annotations

import base64
import json
import re
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any


MAX_SOURCE_BYTES = 5_000_000
USER_AGENT = "nexus16-source-ingest/0.1"


@dataclass(slots=True)
class SourceDocument:
    text: str
    source: str
    source_type: str
    title: str = ""
    metadata: dict[str, Any] | None = None


class HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"}:
            self.skip_depth += 1
        if tag.lower() in {"p", "li", "h1", "h2", "h3", "td", "th", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg", "canvas"} and self.skip_depth:
            self.skip_depth -= 1
        if tag.lower() in {"p", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        text = re.sub(r"[ \t\r\f\v]+", " ", "".join(self.parts))
        text = re.sub(r"\n\s+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def fetch_url(url: str) -> SourceDocument:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http and https URLs are supported")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        content_type = response.headers.get("Content-Type", "")
        body = response.read(MAX_SOURCE_BYTES + 1)
    if len(body) > MAX_SOURCE_BYTES:
        raise ValueError("Source is larger than the 5 MB limit")
    text = decode_document(body, name=Path(parsed.path).name or parsed.netloc, content_type=content_type)
    return SourceDocument(text=text, source=url, source_type="url", title=url)


def fetch_wikipedia(value: str) -> SourceDocument:
    value = value.strip()
    if not value:
        raise ValueError("Wikipedia title or URL is required")
    if value.startswith(("http://", "https://")):
        return fetch_url(value)
    encoded = urllib.parse.quote(value.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    extract = payload.get("extract", "")
    if not extract:
        raise ValueError(f"Wikipedia page {value!r} did not include extract text")
    return SourceDocument(
        text=extract,
        source=url,
        source_type="wiki",
        title=payload.get("title") or value,
        metadata={"page_url": payload.get("content_urls", {}).get("desktop", {}).get("page")},
    )


def decode_uploaded_document(name: str, content_base64: str, content_type: str = "") -> SourceDocument:
    if "," in content_base64 and content_base64.startswith("data:"):
        content_base64 = content_base64.split(",", 1)[1]
    body = base64.b64decode(content_base64)
    if len(body) > MAX_SOURCE_BYTES:
        raise ValueError("Uploaded document is larger than the 5 MB limit")
    text = decode_document(body, name=name, content_type=content_type)
    return SourceDocument(text=text, source=name, source_type="upload", title=name)


def decode_document(body: bytes, *, name: str = "", content_type: str = "") -> str:
    suffix = Path(name).suffix.lower()
    lowered_type = content_type.lower()
    if suffix in {".html", ".htm"} or "html" in lowered_type:
        return html_to_text(body.decode("utf-8", errors="replace"))
    if suffix == ".docx":
        return docx_to_text(body)
    if suffix == ".pdf" or "pdf" in lowered_type:
        return pdf_to_text(body)
    return body.decode("utf-8", errors="replace")


def html_to_text(html: str) -> str:
    extractor = HTMLTextExtractor()
    extractor.feed(html)
    return extractor.text()


def docx_to_text(body: bytes) -> str:
    with zipfile.ZipFile(BytesIO(body)) as archive:
        xml = archive.read("word/document.xml").decode("utf-8", errors="replace")
    text = re.sub(r"<w:tab\s*/>", "\t", xml)
    text = re.sub(r"</w:p>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pdf_to_text(body: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raw = body.decode("latin-1", errors="ignore")
        strings = re.findall(r"\(([^()]{4,})\)", raw)
        text = "\n".join(item.replace(r"\)", ")").replace(r"\(", "(") for item in strings)
        if text.strip():
            return text.strip()
        raise ValueError("PDF text could not be extracted; install pypdf for robust PDF support")
    reader = PdfReader(BytesIO(body))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
