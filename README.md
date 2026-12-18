# Hybrid RAG

Hybrid search over fictional policy documents and an operations handbook, with source citations and abstention when the available evidence does not answer the question. The hosted demo uses Pinecone and Cohere. An equivalent local retrieval pipeline is available for experimentation.

## Live handbook example

**Question:** Which team can approve emergency access to the building after normal hours?

**Verified answer:** The Night Operations Desk is the only team authorized to approve emergency after-hours access requests. [Building Access, lines 17–19](handbook_sample/operations-handbook.md#L17-L19)

This was a live Pinecone and Cohere run. The passage containing form `BA-908` ranked first even though the rule appears near the end of a long section. The same run also distinguished laptop loan extensions from returns and abstained on a missing badge replacement price.

## How the pipeline works

1. **Chunk and index.** Ingestion splits Markdown by heading and keeps the original passage text, a stable chunk ID, and source line ranges. Hosted MiniLM ingestion further splits long sections at up to 200 MiniLM tokens, preferring paragraph breaks. BM25 indexes the same passages and preserves identifiers such as `BA-908`. MiniLM creates the dense embeddings, which the hosted path uploads to Pinecone.
2. **Retrieve and fuse.** BM25 and dense search each return up to 20 candidates. Reciprocal rank fusion combines the two lists using their rank positions and deduplicates by chunk ID.
3. **Rerank.** Cohere reranks the merged candidates on the hosted path. The local path uses a cross-encoder. The larger-handbook demo sends the top three passages to Ollama.
4. **Answer and cite.** In evidence mode, Gemma selects verbatim quotes and the app checks that each quote identifies a supplied passage. In baseline mode, Qwen drafts claims with quotes and the app checks both the verbatim match and entailment. The CLI displays the source line range with each accepted answer and abstains when no evidence or claim survives.

## Setup

Run these commands from the repository root with Python 3.13 and Ollama installed. Start Ollama before running the demo.

```sh
python3.13 -m venv .venv-rag
source .venv-rag/bin/activate
python -m pip install -r rag/requirements.txt
ollama pull gemma3:4b
```

## Sample policy documents

The [sample policies](rag/docs/) cover topics such as remote work, equipment, and expenses. The default ingestion directory is `rag/docs`.

| Question | Expected result |
| --- | --- |
| Who must approve remote work for contractors? | Project sponsor, citing the Exceptions section of `remote-work.md`. |
| How many days in advance must contractors submit a remote work request? | `No supported answer found.` The policy gives no submission deadline. |

### Run locally

```sh
python -m rag --state .state/rag-lesson.json ingest
python rag_demo.py --prompt-version evidence \
  "Who must approve remote work for contractors?" \
  "How many days in advance must contractors submit a remote work request?"
```

The first answer should cite the **Exceptions** section and name the project sponsor. The second should print `No supported answer found.` Local mode requires no API keys. The first run downloads the MiniLM embedding and reranking models if they are missing from the cache.

## Hosted setup

The hosted path uses Pinecone for vector search, local BM25 for keyword search, and Cohere to rerank the fused candidates. Ollama runs the answer model locally in both demos. Create a bring-your-own-vectors Pinecone index with **384 dimensions** and **cosine** similarity. Set `PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, and `COHERE_API_KEY` in your shell.

### Run the sample policy queries with Pinecone and Cohere

```sh
python -m rag --state .state/rag-hosted.json ingest --live --minilm
python rag_demo.py --hosted-state .state/rag-hosted.json \
  --retrieval hybrid-rerank --prompt-version evidence \
  "Who must approve remote work for contractors?" \
  "How many days in advance must contractors submit a remote work request?"
```

A newly written Pinecone namespace can take time to become queryable.

**Hosted smoke test — 2/2 passed.** The approval question returned the project sponsor rule and cited `remote-work.md:L13-L13`. The deadline question abstained. Evidence for a question asking how many days in advance must include an explicit day count. The smoke test covers these two questions. The 31-question benchmark used local retrieval and reranking.

## Larger handbook demo

The [Cedar Grove Office Operations Handbook](handbook_sample/operations-handbook.md) is a separate fictional sample. Its Building Access section spans several chunks, with the emergency approval rule near the end. Equipment Loan Extensions and Equipment Returns describe similar workflows with different approvers.

From the repository root, activate the environment from the local setup and keep Ollama running. Use the same Pinecone index and Cohere credentials described above. The demo uses the baseline prompt with Qwen and saves a separate handbook snapshot.

```sh
source .venv-rag/bin/activate
ollama pull qwen2.5:3b
python -m rag --state .state/rag-handbook.json \
  ingest --live --minilm --docs ./handbook_sample

python -u rag_demo.py \
  --hosted-state .state/rag-handbook.json \
  --retrieval hybrid-rerank --prompt-version baseline --top-k 3 \
  "Which team can approve emergency access to the building after normal hours?" \
  "Who approves requests to keep a borrowed laptop for longer?" \
  "How much does a replacement employee badge cost?"
```

### Sample questions

| Question | Observed result with live Pinecone and Cohere |
| --- | --- |
| Which team can approve emergency access to the building after normal hours? | Night Operations Desk, citing `operations-handbook.md:L17-L19` |
| Who approves requests to keep a borrowed laptop for longer? | Equipment Services, citing `operations-handbook.md:L23-L23` |
| How much does a replacement employee badge cost? | `No supported answer found.` The handbook gives no replacement price. |

## Local benchmark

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

## Limitations

- The benchmark uses fictional policies, and several query rewrites were tuned on the same labeled questions. Performance on unfamiliar handbooks may differ.
- Citation checks verify the quoted passage and, in baseline mode, its support for the claim. A supported claim can still leave part of the question unanswered or apply to a different group.

## Credentials and generated files

Keep API keys in your shell environment. The Git-ignored `.state/` directory can contain source text. Pinecone receives embeddings and chunk IDs. Cohere receives the question and candidate passage text, so use documents approved for that service.
