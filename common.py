import hashlib
import json
import math
import os
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from urllib.request import Request, urlopen


def words(text):
    return re.findall(r"\w+", text.casefold())


def embed(text, live=False):
    if live:
        result = api("embeddings", {"model": embedding_model(), "input": text})
        return result["data"][0]["embedding"], result["usage"]["total_tokens"]
    vector = [0.0] * 128
    for word, count in Counter(words(text)).items():
        bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
        vector[bucket % len(vector)] += count
    return vector, len(words(text))


def embedding_model():
    return os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")


def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Embedding dimensions differ")
    norm = math.sqrt(sum(x*x for x in left) * sum(x*x for x in right))
    return sum(x*y for x, y in zip(left, right)) / norm if norm else 0.0


def api(endpoint, payload):
    request = Request(
        "https://api.openai.com/v1/" + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                 "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def chat(system, data, model=None, structured=True):
    payload = {
        "model": model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(data)}],
    }
    if structured:
        payload["response_format"] = {"type": "json_object"}
    result = api("chat/completions", payload)
    content = result["choices"][0]["message"]["content"]
    if not content:
        raise ValueError("Model returned no content")
    return (json.loads(content) if structured else content), result["usage"]


@contextmanager
def database(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def show(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))
