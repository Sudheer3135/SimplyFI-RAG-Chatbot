"""Run the end-to-end test questions through the real pipeline (FAISS + Groq)
for each configured LLM, check every answer, and write the test report.

Outputs
    evaluation/results/answer_eval.json   raw results for every model
    docs/TEST_REPORT.md                   the assignment's test report

Usage:
    python evaluation/run_answer_eval.py                     # all models
    python evaluation/run_answer_eval.py --models openai/gpt-oss-20b
    python evaluation/run_answer_eval.py --report-only       # rebuild report from saved JSON
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from rag import config  # noqa: E402
from rag.data_loader import UTD_FAQ_SCHEMA, load_builtin_dataset  # noqa: E402
from rag.evaluation import EVAL_DIR, RESULTS_DIR, check_answer, load_json, summarize_answer_eval  # noqa: E402
from rag.llm import GroqLLM  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

RESULTS_PATH = RESULTS_DIR / "answer_eval.json"
REVIEW_PATH = EVAL_DIR / "manual_review.json"
REPORT_PATH = config.PROJECT_ROOT / "docs" / "TEST_REPORT.md"
TYPE_LABELS = {"factual": "Factual", "paraphrased": "Paraphrased", "out_of_dataset": "Out-of-dataset"}


def answer_hash(answer: str) -> str:
    return hashlib.sha256(answer.encode()).hexdigest()[:12]


def run(models: list[str], pause_s: float) -> dict:
    load_dotenv(config.PROJECT_ROOT / ".env")
    tests = load_json(EVAL_DIR / "test_questions.json")["questions"]
    records, _ = load_builtin_dataset(save_processed=False)
    pipeline = RAGPipeline.from_records(records, UTD_FAQ_SCHEMA, "UT Dallas Student FAQ",
                                        index_dir=config.INDEX_DIR)
    llm = GroqLLM()
    available = llm.available_models()
    print("Groq models available:", available)

    output = load_json(RESULTS_PATH) if RESULTS_PATH.exists() else {"runs": {}}
    for model in models:
        if model not in available:
            print(f"Skipping {model}: not served by Groq for this API key")
            continue
        rows = []
        for test in tests:
            result = pipeline.answer(test["question"], llm, model=model)
            check = check_answer(test, result)
            rows.append({**{k: test[k] for k in ("id", "type", "question", "expected_answer", "gold_records")},
                         "result": result.to_dict(), "check": check})
            flag = "PASS" if check["passed"] else "FAIL"
            print(f"[{model}] {test['id']} {flag} ({result.status}/{result.refusal_stage}) {check['reason']}")
            print(f"    -> {result.answer[:160]!r}")
            time.sleep(pause_s)
        output["runs"][model] = {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "settings": {
                "embedding_model": config.EMBEDDING_MODEL,
                "top_k": config.TOP_K,
                "min_similarity": config.MIN_SIMILARITY,
                "temperature": config.LLM_TEMPERATURE,
            },
            "summary": summarize_answer_eval(rows),
            "rows": rows,
        }
        print(model, output["runs"][model]["summary"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    return output


# --- Report ------------------------------------------------------------------------------
def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>").strip()


def _retrieval_cell(row: dict) -> str:
    sent = [r for r in row["result"]["retrieved"] if r["sent_to_llm"]]
    if not sent:
        top = row["result"]["retrieved"][0]
        return f"none ≥ {config.MIN_SIMILARITY} (top: #{top['record_id']}, {top['score']:.2f})"
    gold = set(row["gold_records"])
    parts = []
    for r in sent:
        mark = "**" if r["record_id"] in gold else ""
        cite = " cited" if r["cited"] else ""
        parts.append(f"{mark}#{r['record_id']}{mark} ({r['score']:.2f}{cite})")
    return ", ".join(parts)


def _manual_verdict(model_reviews: dict, row: dict) -> str:
    """A review counts only for the exact answer text it was written for."""
    review = model_reviews.get(row["id"])
    if review and review.get("answer_sha") == answer_hash(row["result"]["answer"]):
        return review["verdict"] + (f" — {review['note']}" if review.get("note") else "")
    return "not reviewed"


def write_report(output: dict) -> None:
    reviews = load_json(REVIEW_PATH) if REVIEW_PATH.exists() else {}
    primary = config.DEFAULT_LLM_MODEL
    if primary not in output["runs"]:
        primary = next(iter(output["runs"]))
    run_data = output["runs"][primary]
    model_reviews = reviews.get(primary, {})
    type_counts = ", ".join(
        f"{sum(r['type'] == t for r in run_data['rows'])} {label.lower()}" for t, label in TYPE_LABELS.items()
    )

    lines = [
        "# Test Report — RAG Dataset Chatbot (UT Dallas Student FAQ)",
        "",
        f"*Generated by `evaluation/run_answer_eval.py` from a real run on {run_data['generated_at']} (UTC).*",
        "",
        "## Setup",
        "",
        f"- **LLM:** `{primary}` on Groq, temperature {run_data['settings']['temperature']}",
        f"- **Embeddings:** `{run_data['settings']['embedding_model']}`, FAISS `IndexFlatIP` (cosine similarity)",
        f"- **Retrieval:** top-k = {run_data['settings']['top_k']}, similarity floor = {run_data['settings']['min_similarity']}",
        f"- **Questions:** {len(run_data['rows'])} ({type_counts})",
        "",
        "## How grounding was judged",
        "",
        "1. **Automatic check** (`rag/evaluation.py`):",
        "   - *Factual / paraphrased:* the answer must contain every required fact from the expected answer, the gold record must be among the chunks sent to the LLM, and the answer must cite that record.",
        f"   - *Out-of-dataset:* the answer must be exactly \"{config.NOT_FOUND_MESSAGE}\"",
        "2. **Manual review:** each actual answer was read against the retrieved records to confirm that every statement is supported by them (no added facts). The review is tied to the exact answer text; an answer that changes on a re-run shows as *not reviewed*.",
        "",
        "In the *Records sent to LLM* column, **bold** = gold record, the number in brackets = cosine similarity, *cited* = cited in the answer.",
        "",
        "## Summary",
        "",
        "| Model | Factual | Paraphrased | Out-of-dataset | Overall | Mean latency |",
        "|---|---|---|---|---|---|",
    ]
    for model, data in output["runs"].items():
        s = data["summary"]
        cells = [f"{s[t]['passed']}/{s[t]['total']}" if t in s else "–" for t in TYPE_LABELS]
        lines.append(f"| `{model}` | {' | '.join(cells)} | **{s['overall']['passed']}/{s['overall']['total']}** | {s['mean_latency_s']} s |")
    lines += ["", f"## Results — `{primary}`", ""]
    lines += [
        "| ID | Type | Question | Expected answer | Actual answer | Records sent to LLM | Auto check | Manual review |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in run_data["rows"]:
        answer = row["result"]["answer"]
        manual = _manual_verdict(model_reviews, row)
        refusal = row["result"]["refusal_stage"]
        auto = ("✅ " if row["check"]["passed"] else "❌ ") + row["check"]["reason"]
        if refusal:
            auto += f" (refused at {refusal} stage)"
        lines.append(
            f"| {row['id']} | {TYPE_LABELS[row['type']]} | {_cell(row['question'])} | {_cell(row['expected_answer'])} "
            f"| {_cell(answer)} | {_retrieval_cell(row)} | {_cell(auto)} | {_cell(manual)} |"
        )

    others = [m for m in output["runs"] if m != primary]
    for model in others:
        data = output["runs"][model]
        lines += ["", f"## Comparison run — `{model}`", "",
                  f"*Run on {data['generated_at']} (UTC); same questions and settings.*", "",
                  "| ID | Actual answer | Auto check | Manual review |", "|---|---|---|---|"]
        for row in data["rows"]:
            auto = ("✅ " if row["check"]["passed"] else "❌ ") + row["check"]["reason"]
            lines.append(f"| {row['id']} | {_cell(row['result']['answer'])} | {_cell(auto)} "
                         f"| {_cell(_manual_verdict(reviews.get(model, {}), row))} |")

    notes_path = EVAL_DIR / "report_notes.md"
    if notes_path.exists():
        lines += ["", notes_path.read_text().strip()]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=config.LLM_MODELS)
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between requests (rate limits)")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    output = load_json(RESULTS_PATH) if args.report_only else run(args.models, args.pause)
    write_report(output)


if __name__ == "__main__":
    main()
