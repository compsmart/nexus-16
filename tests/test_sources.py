import base64
import zipfile
from io import BytesIO

from nexus16.sources import decode_uploaded_document, docx_to_text, html_to_text, pdf_to_text


def test_html_to_text_removes_script_and_keeps_body_text():
    text = html_to_text(
        """
        <html><head><script>ignore()</script></head>
        <body><h1>France</h1><p>Paris is the capital of France.</p></body></html>
        """
    )

    assert "ignore" not in text
    assert "Paris is the capital of France." in text


def test_uploaded_text_document_decodes_base64():
    payload = base64.b64encode(b"France has capital Paris.").decode("ascii")

    document = decode_uploaded_document("facts.txt", payload, "text/plain")

    assert document.source_type == "upload"
    assert "France has capital Paris." in document.text


def test_docx_to_text_extracts_document_xml():
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml",
            "<w:document><w:body><w:p><w:r><w:t>Paris is in France.</w:t></w:r></w:p></w:body></w:document>",
        )

    assert docx_to_text(buffer.getvalue()) == "Paris is in France."


def test_pdf_without_optional_dependency_uses_text_fallback(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pypdf", None)

    assert pdf_to_text(b"%PDF-1.4 (Paris is in France.) Tj") == "Paris is in France."
