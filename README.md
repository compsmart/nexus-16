# NEXUS-16

Runnable Python implementation of the NEXUS-16 demo spec.

## Quick Start

```powershell
python -m pip install -e ".[dev]"
nexus16 doctor
pytest
```

Full validation and live ingestion use `GOOGLE_API_KEY` and the Gemini model
`gemini-2.5-flash-lite`.

The default config reads the key from the `GOOGLE_API_KEY` environment
variable. For a private local config, set `ingestion.google_api_key` instead;
doctor and the web UI report only whether a key is present, not the key value.

```powershell
nexus16 validate --profile smoke
nexus16 ingest --text-file data/fixtures/sample_country.txt
nexus16 query "What country has Paris as capital?"
nexus16 web
```

The web UI can ingest manual triples, pasted text, Wikipedia titles or URLs,
web page URLs, and uploaded text/HTML/Markdown/CSV/JSON/XML/DOCX/PDF files.
Source ingestion first preprocesses the raw material with Gemini into clean
fact-extraction text, then runs the normal NEXUS-16 extraction cycle.
