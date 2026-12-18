import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "rag" / "eval_cases.jsonl"
MANUAL_REVIEW_IDS = {"contractor-approval-vocabulary-shift"}
RETRIEVAL_MODES = ("bm25", "minilm", "hybrid", "hybrid-rerank")


def run_case(question, mode, prompt_version="baseline", hosted_state=None):
    command = [
        sys.executable, str(ROOT / "rag_demo.py"), "--json",
        "--retrieval", mode, "--prompt-version", prompt_version,
    ]
    if hosted_state is not None:
        command.extend(["--hosted-state", str(hosted_state)])
    command.extend(["--", question])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        last_line = detail.splitlines()[-1] if detail else "No diagnostic output"
        raise RuntimeError(last_line)

    return json.loads(completed.stdout)


def score_case(case, result):
    status = result["status"]
    if status == "error":
        return "ERROR", "Generation did not finish"

    if case["id"] in MANUAL_REVIEW_IDS:
        return "REVIEW", "The policy does not define 'external workers'"

    if not case["answerable"]:
        if status == "abstained":
            return "PASS", "Abstained"
        return "FAIL", "Answered an unanswerable question"

    if status != "answered":
        return "FAIL", "No answer for an answerable question"

    expected_answer = case["expected_answer"].casefold()
    for citation in result["citations"]:
        matches_source = (
            citation["source"] == case["expected_source"]
            and citation["section"] == case["expected_section"]
        )
        if matches_source and expected_answer in citation["claim"].casefold():
            return "PASS", "Expected answer text and source matched in the same claim"

    return "REVIEW", "Inspect the answer wording and cited evidence"


def evaluate_mode(mode, cases, prompt_version, hosted_state):
    print(f"\n=== {mode} ===", flush=True)
    counts = Counter()
    timings = []

    for case in cases:
        print(f"\n{case['id']} — {case['question']}", flush=True)

        try:
            result = run_case(case["question"], mode, prompt_version, hosted_state)
        except (RuntimeError, json.JSONDecodeError) as error:
            counts["ERROR"] += 1
            print(f"  ERROR: {error}")
            continue

        outcome, detail = score_case(case, result)
        counts[outcome] += 1
        if outcome != "ERROR":
            timings.append(result["elapsed_ms"])
        print(f"  {outcome}: {detail} ({result['elapsed_ms']:.0f} ms)")
        for citation in result["citations"]:
            print(f"  Claim: {citation['claim']}")
            print(f"  Source: {citation['source']} / {citation['section']}")
            print(f"  Quote: {citation['quote']}")

    return counts, timings


def main():
    parser = argparse.ArgumentParser(description="Compare RAG answer quality.")
    parser.add_argument("--retrieval", choices=RETRIEVAL_MODES)
    parser.add_argument("--prompt-version", choices=("baseline", "focused"), default="baseline")
    parser.add_argument("--hosted-state", type=Path, help="Use a Pinecone MiniLM index and Cohere reranking")
    args = parser.parse_args()
    modes = (args.retrieval,) if args.retrieval else RETRIEVAL_MODES
    cases = [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Prompt version: {args.prompt_version}")
    hosted_state = args.hosted_state.resolve() if args.hosted_state else None
    summaries = [
        (mode, *evaluate_mode(mode, cases, args.prompt_version, hosted_state))
        for mode in modes
    ]

    print("\nMode              PASS  FAIL  REVIEW  ERROR  Median")
    for mode, counts, timings in summaries:
        latency = f"{median(timings):.0f} ms" if timings else "n/a"
        print(
            f"{mode:<17} {counts['PASS']:>4}  {counts['FAIL']:>4}  "
            f"{counts['REVIEW']:>6}  {counts['ERROR']:>5}  {latency:>8}"
        )


if __name__ == "__main__":
    main()
