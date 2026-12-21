"""Live PDF OCR evaluation. Run with the hosted credentials and Ollama configured."""
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pypdfium2
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import rag_web

HEADER = {"X-RAG-Workspace": "pdf"}
FIRST_PAGE = "The reception desk closes at six."
RULE = "The Archive Desk approves locker extensions."


def make_text_page(text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=400)
    name = NameObject
    page[name("/Resources")] = DictionaryObject({
        name("/Font"): DictionaryObject({name("/F1"): DictionaryObject({
            name("/Type"): name("/Font"), name("/Subtype"): name("/Type1"),
            name("/BaseFont"): name("/Helvetica"),
        })}),
    })
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 20 Tf 35 330 Td ({text}) Tj ET".encode())
    page[name("/Contents")] = writer._add_object(stream)
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def rasterize(pdf):
    result = io.BytesIO()
    with pypdfium2.PdfDocument(pdf) as document:
        document[0].render(scale=3).to_pil().convert("RGB").save(result, format="PDF", resolution=216)
    return result.getvalue()


def fixture(ocr_pages):
    writer = PdfWriter()
    for page, text in enumerate((FIRST_PAGE, RULE), 1):
        pdf = make_text_page(text)
        if page in ocr_pages:
            pdf = rasterize(pdf)
        writer.add_page(PdfReader(io.BytesIO(pdf)).pages[0])
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def check_document(client, label, ocr_pages):
    document = fixture(ocr_pages)
    original_pages = PdfReader(io.BytesIO(document)).pages
    for number, page in enumerate(original_pages, 1):
        assert bool(page.extract_text().strip()) == (number not in ocr_pages)
    response = client.post(
        "/api/documents", headers=HEADER,
        files={"file": (label + ".pdf", document, "application/pdf")},
    )
    assert response.status_code == 201, response.text
    info = response.json()
    assert info["text_pages"] == 2 and info["ocr_pages"] == len(ocr_pages), info
    assert not info["unreadable_pages"], info
    endpoint = f"/api/documents/{info['id']}/ask"

    response = client.post(endpoint, headers=HEADER, json={"question": "Who approves locker extensions?"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["status"] == "answered", answer
    assert answer["citations"] and all(
        citation["page"] == 2 and "archive desk" in citation["claim"].casefold()
        for citation in answer["citations"]
    ), answer
    for citation in answer["citations"]:
        url = citation["url"]
        assert url.endswith("/pdf/pages/2")
        linked = client.get(url)
        assert linked.status_code == 200
        assert client.get(url.rsplit("/pages", 1)[0]).content == document
        assert "Page 2 of 2" in linked.text and "Previous page" in linked.text
        assert client.get(url + "/image").headers["content-type"] == "image/png"
        assert citation["extraction"] == ("ocr" if 2 in ocr_pages else "text")
        assert "archive desk" in citation["quote"].casefold()

    response = client.post(endpoint, headers=HEADER, json={"question": "How much does a locker extension cost?"})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["status"] == "abstained" and not answer["citations"], answer
    print(f"PASS {label} – verified Page 2 citation and abstention", flush=True)


if __name__ == "__main__":
    required = ("PINECONE_API_KEY", "PINECONE_INDEX_HOST", "COHERE_API_KEY")
    if any(not os.getenv(key) for key in required):
        raise SystemExit("Export the hosted credentials before running this live check.")
    with TemporaryDirectory() as directory, patch.object(
        rag_web, "UPLOADS", Path(directory)
    ), TestClient(rag_web.app) as client:
        for label, pages in (("text", set()), ("scanned", {1, 2}), ("mixed", {2})):
            check_document(client, label, pages)
