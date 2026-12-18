import json
from collections import defaultdict
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer

from common import cosine
from rag.__main__ import bm25

docs = json.loads(Path(".state/rag-lesson.json").read_text())["docs"]
cases = [
    json.loads(line)
    for line in Path("rag/eval_cases.jsonl").read_text().splitlines()
    if line.strip()
]

chunk_ids = list(docs)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
vectors = dict(
    zip(chunk_ids, embedder.encode([docs[key]["text"] for key in chunk_ids]))
)

methods = ("BM25", "MiniLM", "Hybrid", "Hybrid + reranking")
cutoffs = (1, 3, 5)
recalls = {method: dict.fromkeys(cutoffs, 0.0) for method in methods}
answerable_count = 0

for case in cases:
    if not case["answerable"]:
        print(f"\n{case['id']}: reserved for the abstention test")
        continue

    question = case["question"]
    expected_ids = {
        key for key, chunk in docs.items()
        if chunk["source"].rsplit(":L", 1)[0] == case["expected_source"]
        and chunk["section"] == case["expected_section"]
    }
    if not expected_ids:
        raise SystemExit(f"No indexed source matches the label for {case['id']}")

    answerable_count += 1
    keyword = bm25(question, docs)[:20]
    query_vector = embedder.encode([question])[0]
    semantic = sorted(
        chunk_ids,
        key=lambda key: cosine(query_vector, vectors[key]),
        reverse=True,
    )[:20]

    fusion_scores = defaultdict(float)
    for ranking in (keyword, semantic):
        for rank, key in enumerate(ranking, start=1):
            fusion_scores[key] += 1 / (60 + rank)

    hybrid = sorted(fusion_scores, key=fusion_scores.get, reverse=True)
    scores = reranker.predict([(question, docs[key]["text"]) for key in hybrid])
    reranked = [
        key for key, _ in sorted(
            zip(hybrid, scores), key=lambda pair: pair[1], reverse=True
        )
    ]

    print(f"\n{case['id']} — {question}")
    for method, ranking in zip(methods, (keyword, semantic, hybrid, reranked)):
        first_rank = next(
            (rank for rank, key in enumerate(ranking, 1) if key in expected_ids),
            "missing",
        )
        print(f"  {method:<20} first expected rank: {first_rank}")
        for k in cutoffs:
            recalls[method][k] += len(expected_ids.intersection(ranking[:k])) / len(expected_ids)

if not answerable_count:
    raise SystemExit("Add at least one answerable evaluation case.")

print(f"\nAverage recall across {answerable_count} answerable cases")
for method in methods:
    metrics = "  ".join(
        f"Recall@{k}={recalls[method][k] / answerable_count:.2f}"
        for k in cutoffs
    )
    print(f"  {method:<20} {metrics}")