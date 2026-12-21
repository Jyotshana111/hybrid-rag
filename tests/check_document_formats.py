"""Live document upload and citation evaluation. Requires Ollama and hosted credentials."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient

import rag_web
from check_pdf_ocr import HEADER, RULE, fixture


def word_document():
    document = Document()
    document.add_paragraph("Reception closes at six.")
    document.add_paragraph(RULE)
    data = io.BytesIO()
    document.save(data)
    return data.getvalue()


def upload(client, name, data, ocr=False):
    return client.post(
        "/api/documents", headers=HEADER, files={"file": (name, data)},
        data={"ocr": str(ocr).lower()},
    )


def check_format(client, suffix, data, line):
    response = upload(client, f"office.{suffix}", data)
    assert response.status_code == 201, response.text
    info = response.json()
    assert info["format"] == suffix and info["ocr_pages"] == 0
    endpoint = f"/api/documents/{info['id']}/ask"
    response = client.post(endpoint, headers=HEADER, json={"question": "Who approves locker extensions?"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["status"] == "answered" and answer["citations"], answer
    for citation in answer["citations"]:
        assert "archive desk" in citation["claim"].casefold()
        assert "archive desk" in citation["quote"].casefold()
        url, _, anchor = citation["url"].partition("#")
        linked = client.get(url)
        assert linked.status_code == 200
        if suffix == "pdf":
            assert citation["page"] == 2 and url.endswith("/pdf/pages/2")
            assert "Page 2 of 2" in linked.text and "Previous page" in linked.text
            assert client.get(url + "/image").headers["content-type"] == "image/png"
            assert client.get(url.rsplit("/pages", 1)[0]).content == data
        else:
            assert citation["line_start"] == line and anchor == f"L{line}"
            assert f'id="L{line}"' in linked.text and RULE in linked.text
            if suffix == "md":
                assert "&lt;script&gt;" in linked.text

    response = client.post(endpoint, headers=HEADER, json={"question": "How much does a locker extension cost?"})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "abstained", response.json()
    print(f"PASS {suffix.upper()}: upload, source citation, and missing-price abstention", flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as directory, patch.object(
        rag_web, "UPLOADS", Path(directory)
    ), TestClient(rag_web.app) as client:
        for suffix, data, line in (
            ("pdf", fixture(set()), None),
            ("txt", f"Reception closes at six.\n{RULE}".encode(), 2),
            ("md", f"# Operations\n\n## Lockers\n{RULE}\n<script>".encode(), 4),
            ("docx", word_document(), 2),
        ):
            check_format(client, suffix, data, line)

        response = upload(client, "scan.pdf", fixture({1, 2}))
        assert response.status_code == 422 and "Enable OCR" in response.json()["detail"]
        print("PASS: image-only PDF with OCR disabled is rejected with an actionable message", flush=True)
