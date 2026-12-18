import json
from pathlib import Path
from urllib.request import Request, urlopen


SCHEMA = {
    "type": "object",
    "properties": {
        "scope_quote": {"type": "string"},
        "answers_question": {"type": "boolean"},
    },
    "required": ["scope_quote", "answers_question"],
}

SYSTEM_PROMPT = (
    "Use requested_group exactly as supplied. "
    "If requested_group is empty, check whether the passage supports the claim "
    "and the claim answers the question. Leave scope_quote empty. "
    "If a specific group is named, copy an exact quote from the passage "
    "that establishes the rule applies to that group. "
    "If the passage does not establish this, use an empty scope_quote "
    "and set answers_question to false. "
    "A general instruction alone is insufficient evidence for a "
    "question about a specific group."
)


def main():
    docs = json.loads(Path(".state/rag-lesson.json").read_text())["docs"]
    passages = {
        doc["section"]: doc["text"] for doc in docs.values()
        if doc["source"].startswith("remote-work.md:")
    }
    manager_claim = "Managers must approve requests before the first remote workday."
    sponsor_claim = "Contractors need written approval from their project sponsor."
    cases = [
        ("Who must approve requests before the first remote workday?",
         "", "Approval", manager_claim, True),
        ("Whose sign-off is needed before external workers can work from home?",
         "external workers", "Approval", manager_claim, False),
        ("Who gives contractors written approval?",
         "contractors", "Exceptions", sponsor_claim, True),
    ]

    for question, group, section, claim, expected in cases:
        print(f"\nChecking: {question}")
        print("Supplied group:", group or "(none)")
        passage = passages.get(section, "")
        if claim not in passage:
            raise SystemExit(f"Expected claim missing from the indexed {section} passage.")
        evidence = {
            "question": question,
            "requested_group": group,
            "claim": claim,
            "passage": passage,
        }
        payload = {
            "model": "qwen2.5:3b",
            "stream": False,
            "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 192},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(evidence)},
            ],
        }
        request = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=60) as response:
            result = json.load(response)

        if result.get("done_reason") != "stop":
            print("Check did not finish:", result.get("done_reason"))
            continue

        decision = json.loads(result["message"]["content"])
        print(json.dumps(decision, indent=2))
        actual = decision["answers_question"]
        if actual and group:
            scope_quote = decision["scope_quote"]
            if scope_quote not in passage or group.casefold() not in scope_quote.casefold():
                print(f"Scope check rejected the quote for group: {group}")
                actual = False

        outcome = "PASS" if actual is expected else "FAIL"
        print(f"Expected: {expected} | Final: {actual} | {outcome}")


if __name__ == "__main__":
    main()
