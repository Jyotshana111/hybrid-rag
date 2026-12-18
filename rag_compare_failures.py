import json

from rag_answer_eval import CASES_PATH, run_case, score_case


MODES = ("hybrid", "hybrid-rerank")


def evaluate(case, mode):
    try:
        result = run_case(case["question"], mode)
    except (RuntimeError, json.JSONDecodeError) as error:
        return "ERROR", str(error), []

    outcome, detail = score_case(case, result)
    return outcome, detail, result["citations"]


def main():
    cases = [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    differences = 0

    for case in cases:
        print(f"Checking {case['id']}...", flush=True)
        results = {mode: evaluate(case, mode) for mode in MODES}

        outcomes = {result[0] for result in results.values()}
        if len(outcomes) == 1 and outcomes == {"PASS"}:
            continue

        if len(outcomes) > 1:
            differences += 1

        print(f"\n{case['question']}")
        if case["answerable"]:
            print(f"  Expected answer: {case['expected_answer']}")
            print(
                f"  Expected source: {case['expected_source']} "
                f"/ {case['expected_section']}"
            )
        else:
            print("  Expected result: abstain")

        for mode, (outcome, detail, citations) in results.items():
            print(f"  {mode}: {outcome} — {detail}")
            for citation in citations:
                print(f"    Claim: {citation['claim']}")
                print(f"    Source: {citation['source']} / {citation['section']}")
                print(f"    Quote: {citation['quote']}")
        print()

    print(f"Different outcomes: {differences} of {len(cases)} questions")


if __name__ == "__main__":
    main()