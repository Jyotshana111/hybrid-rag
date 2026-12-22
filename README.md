# Agentic Hybrid RAG

Agentic Hybrid RAG is a local document Q&A workspace for policy and operations documents. Upload a PDF, TXT, Markdown, or DOCX file, ask a question, and inspect the evidence behind the answer. The web agent can search again, ask for clarification, or abstain based on the evidence it finds.

## 1. Technical problem

Engineers answering a support ticket, diagnosing an incident, or onboarding to a service often have to search across runbooks, design notes, and operational guidance. The request may use different words than the documentation, while an error code, command flag, or service name may need an exact match. The relevant instruction can also depend on the environment or version.

A document Q&A system has two jobs. First, it must retrieve passages that match both the terminology and the intent of the question. Then it must produce an answer whose claims can be checked against those passages. A plausible answer based on a related runbook can send an engineer down the wrong path, especially when the documents omit a prerequisite or describe a different environment.

Agentic Hybrid RAG combines keyword and semantic search, reranks the evidence against the question, and verifies each accepted claim against a supporting quote. It links answers back to the source and abstains when no claim passes verification.

## 2. Architecture

![Agentic Hybrid RAG architecture showing document ingestion, hybrid retrieval, verification, and the decision to answer, clarify, retry, or abstain](docs/architecture.png)

1. **Ingest.** Extract text from the upload and split it into chunks. Keep page numbers for PDFs and source lines for TXT, Markdown, and extracted DOCX paragraphs. Build local BM25 data and store MiniLM embeddings in a Pinecone namespace for that upload.
2. **Search.** Split explicit compound questions into up to three parts. For each part, retrieve up to 20 candidates each from BM25 and Pinecone, fuse their rankings with reciprocal rank fusion, and send the merged candidates to Cohere. Keep the top three reranked passages.
3. **Generate and verify.** Qwen drafts claims and quotes through Ollama. A quote must appear verbatim in its retrieved chunk, and the DeBERTa entailment model must accept it as support for the claim. If a short quote is inconclusive, the verifier can check a longer verbatim excerpt from the same chunk.
4. **Decide.** Gemma assesses whether the verified evidence answers the question part. The agent can return citations, ask a targeted clarification when the evidence leaves multiple plausible interpretations, or refine the search and retry once. Exact identifiers are carried into the retry. The original question part still guides generation and assessment.
5. **Respond.** Show verified claims, linked evidence, and the decision trace. If only some parts are supported, keep those answers and identify the unresolved parts. If no evidence answers the question after the retry, abstain.

### Why Agentic?

The handbook’s laptop-extension question can finish after one search. The badge-price question triggers a retry and then abstains because the handbook never states a price. The difference is that the agent decides what to do after checking the evidence. Each retry runs the same hybrid search and reranking pipeline.

The agent searches the uploaded document. **Summarize this document** uses a separate path that samples up to five pages or text locations and verifies each summary claim. The CLI provides fixed retrieval modes for comparison.

## 3. Technology stack

| Layer | Implementation |
| --- | --- |
| Document workspace | FastAPI and HTML, CSS, and JavaScript |
| Document parsing | pypdf, UTF-8 text, and python-docx |
| PDF viewing and optional OCR | PDFium page rendering and English Apple Vision OCR on macOS |
| Retrieval | BM25 and MiniLM embeddings in Pinecone |
| Fusion and reranking | Reciprocal rank fusion and Cohere Rerank |
| Answer generation and verification | Qwen 2.5 3B via Ollama, exact quote matching, and a local DeBERTa NLI verifier |
| Agent assessment | Gemma 3 4B via Ollama |

## 4. Project layout

| Path | Purpose |
| --- | --- |
| `rag_web.py`, `rag_web.html` | Document upload, agent orchestration, chat, and citation viewers |
| `rag/__main__.py` | Ingestion, BM25, Pinecone, and Cohere integration |
| `rag_demo.py` | Retrieval, answer generation, and verification |
| `rag_pdf_ocr.py` | OCR for image-only PDF pages |
| `handbook_sample/`, `rag/docs/` | Fictional handbook and policy fixtures |
| `rag_eval.py`, `rag_answer_eval.py`, `tests/` | Retrieval, answer, and upload checks |

## 5. Setup and run

From the repository root, create the environment with Python 3.13. Install Ollama, start it, and pull Qwen for answer generation and Gemma for the web agent’s evidence assessment and evidence-mode CLI demos.

```sh
python3.13 -m venv .venv-rag
source .venv-rag/bin/activate
python -m pip install -r rag/requirements.txt
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

Create a Pinecone bring-your-own-vectors index with **384 dimensions** and **cosine** similarity. Export `PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, and `COHERE_API_KEY` in the terminal that runs the server. If you already keep these exported variables in a local `.env`, load it with `source ./.env`. Keep that file out of Git.

```sh
python -m uvicorn rag_web:app --host 127.0.0.1 --port 8000
```

Open [the document workspace](http://127.0.0.1:8000/). Local retrieval in the CLI can run without hosted credentials.

## 6. Document upload demo

1. Download the fictional Cedar Grove handbook from **Try a sample document**, or use the files linked below.
2. Select **Upload document**, choose the file, and index it.
3. Select a sample question and click **Ask**.
4. Open a link in **Verified sources**. PDF links start on the cited page in a viewer with page navigation. TXT and Markdown links highlight a source line. DOCX links highlight a line in the extracted paragraph text.

[PDF](handbook_sample/operations-handbook.pdf) · [TXT](handbook_sample/operations-handbook.txt) · [Markdown](handbook_sample/operations-handbook.md) · [DOCX](handbook_sample/operations-handbook.docx)

| Try asking | Verified result from the four-page PDF run |
| --- | --- |
| Which team can approve emergency access to the building after normal hours? | Night Operations Desk, page 2 |
| Who approves requests to keep a borrowed laptop for longer? | Equipment Services, page 3 |
| Who approves a laptop loan extension, and where should I bring a borrowed laptop when returning it? | Equipment Services approves extensions. Return the laptop to the IT Asset Desk. Both citations point to page 3. |
| How much does a replacement employee badge cost? | `No supported answer found.` |

**Summarize this document** samples up to five pages or text locations and verifies each summary claim. The OCR checkbox enables English Apple Vision OCR on macOS for pages without selectable text.

## 7. API endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Open the workspace |
| `GET /api/samples/{format}` | Download a sample in `pdf`, `txt`, `md`, or `docx` format |
| `POST /api/documents` | Upload and index a document with an optional OCR setting |
| `POST /api/documents/{id}/ask` | Run the agent or overview flow and return answers, citations, and an agent trace when available |
| `GET /api/documents/{id}/pdf` | Serve the original PDF |
| `GET /api/documents/{id}/pdf/pages/{page}` | Browse the PDF starting at the cited page |
| `GET /api/documents/{id}/source` | View numbered lines for a text or Word upload |

## 8. CLI demos

These commands exercise the fixed retrieval and answer modes. The web API runs the agent described in the Architecture section.

### Sample policy documents

The [sample policies](rag/docs/) cover topics such as remote work, equipment, and expenses. The default ingestion directory is `rag/docs`.

| Question | Expected result |
| --- | --- |
| Who must approve remote work for contractors? | Project sponsor, citing the Exceptions section of `remote-work.md`. |
| How many days in advance must contractors submit a remote work request? | `No supported answer found.` The policy gives no submission deadline. |

#### Run locally

```sh
python -m rag --state .state/rag-lesson.json ingest
python rag_demo.py --prompt-version evidence \
  "Who must approve remote work for contractors?" \
  "How many days in advance must contractors submit a remote work request?"
```

The first answer should cite the **Exceptions** section and name the project sponsor. The second should print `No supported answer found.` Local mode requires no API keys. The first run downloads the MiniLM embedding and reranking models if they are missing from the cache.

#### Run with Pinecone and Cohere

```sh
python -m rag --state .state/rag-hosted.json ingest --live --minilm
python rag_demo.py --hosted-state .state/rag-hosted.json \
  --retrieval hybrid-rerank --prompt-version evidence \
  "Who must approve remote work for contractors?" \
  "How many days in advance must contractors submit a remote work request?"
```

A newly written Pinecone namespace can take time to become queryable.

**Hosted smoke test — 2/2 passed.** The approval question returned the project sponsor rule and cited `remote-work.md:L13-L13`. The deadline question abstained. Evidence for a question asking how many days in advance must include an explicit day count. The smoke test covers these two questions. The 31-question benchmark used local retrieval and reranking.

### Larger handbook demo

The [Cedar Grove Office Operations Handbook](handbook_sample/operations-handbook.md) is a separate fictional sample. Its Building Access section spans several chunks, with the emergency approval rule near the end. Equipment Loan Extensions and Equipment Returns describe similar workflows with different approvers.

From the repository root, activate the environment from the local setup and keep Ollama running. Use the same Pinecone index and Cohere credentials described above. The demo uses the baseline prompt with Qwen and saves a separate handbook snapshot. Use a Markdown-only staging directory to keep the equivalent TXT download out of this CLI corpus.

```sh
source .venv-rag/bin/activate
ollama pull qwen2.5:3b
handbook_dir="$(mktemp -d)"
cp handbook_sample/operations-handbook.md "$handbook_dir/"
python -m rag --state .state/rag-handbook.json \
  ingest --live --minilm --docs "$handbook_dir"

python -u rag_demo.py \
  --hosted-state .state/rag-handbook.json \
  --retrieval hybrid-rerank --prompt-version baseline --top-k 3 \
  "Which team can approve emergency access to the building after normal hours?" \
  "Who approves requests to keep a borrowed laptop for longer?" \
  "How much does a replacement employee badge cost?"
```

#### Sample questions

| Question | Observed result with live Pinecone and Cohere |
| --- | --- |
| Which team can approve emergency access to the building after normal hours? | Night Operations Desk, citing `operations-handbook.md:L17-L19` |
| Who approves requests to keep a borrowed laptop for longer? | Equipment Services, citing `operations-handbook.md:L23-L23` |
| How much does a replacement employee badge cost? | `No supported answer found.` The handbook gives no replacement price. |

## 9. Evaluation

### Live web agent checks

| Case | Observed result |
| --- | --- |
| Exact ID `BA-908` | Night Operations Desk, PDF page 2 |
| Ambiguous laptop request | Asked whether the user meant extending the loan or returning the laptop |
| Two-part laptop question | Returned Equipment Services and the IT Asset Desk, both cited on PDF page 3 |
| Injected initial retrieval miss | A live retry recovered the verified `BA-908` answer |
| Missing badge replacement price | Rewrote the query, searched again, and abstained |

These are smoke and regression checks. The local benchmark below measures the fixed retrieval modes.

### Local benchmark

The benchmark used 20 fictional documents, 23 chunks, and 31 labeled questions, including 29 answerable and two unanswerable cases. Each labeled question was evaluated with four local retrieval configurations.

| Retrieval mode         | Recall@5 | Passed | Failed | Manual review |
| ---------------------- | -------: | -----: | -----: | ------------: |
| BM25                   |    28/29 |     28 |      2 |             1 |
| MiniLM vector search   |    29/29 |     29 |      1 |             1 |
| Hybrid RRF             |    29/29 |     29 |      1 |             1 |
| Hybrid RRF + reranking |    29/29 |     30 |      0 |             1 |

Recall@5 counts answerable questions whose expected source appeared in the first five results. The outcome columns cover all 31 questions.

Local hybrid + reranking correctly abstained on both unanswerable questions. Its historical baseline used Qwen and the original queries and recorded 26 passes, four failures, and one review. The table records the local benchmark before the explicit day-count check added during hosted smoke testing.

For answerable questions, the automated scorer checks whether the expected answer words and expected source appear in the same citation record. The external-workers question remains under manual review because the policy does not explicitly define that phrase as contractors. The policy glossary and the parking and courier question rewrites were tuned using this evaluation set. These results measure performance on the labeled set.

To rerun the evidence-mode answer evaluation with the current code:

```sh
python - <<'PYTHON'
import json

from rag_answer_eval import CASES_PATH, RETRIEVAL_MODES, evaluate_mode

cases = [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]
for mode in RETRIEVAL_MODES:
    counts, _ = evaluate_mode(mode, cases, "evidence", None)
    print(mode, dict(counts))
PYTHON
```

### Upload and citation checks

With hosted credentials exported and Ollama running, run these commands from the repository root:

```sh
PYTHONPATH=. python tests/check_document_formats.py
PYTHONPATH=. python tests/check_pdf_ocr.py
```

The first command checks PDF, TXT, Markdown, and DOCX uploads, cited locations, and abstention. Run the second on macOS to cover text, scanned, and mixed PDFs. The checks write synthetic vectors to separate Pinecone namespaces.

## 10. Limitations and document handling

- This is a local, single-user workspace. Each upload creates a separate Pinecone namespace and a local snapshot under the Git-ignored `.state/pdf-uploads/` directory.
- Pinecone receives embeddings and chunk IDs. Cohere receives questions and candidate passage text. Ollama generates answers and assesses evidence locally. Use documents approved for the configured services.
- Uploads are limited to 20 MB and PDFs to 200 pages. TXT and Markdown use UTF-8. DOCX extraction covers paragraph text, and OCR is optional and English-only on macOS.
- The benchmark uses fictional policies, and some query rewrites were tuned on the same labeled set. Quote verification and evidence assessment can still miss a relevant answer. The agent supports up to three explicit question parts and one retry per part.
