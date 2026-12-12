"""Evaluation helpers shared by the scripts in evaluation/ and the Evaluation page.

Retrieval metrics
    Hit@k  - share of answerable queries whose gold record is among the top-k chunks.
    MRR    - mean of 1/rank of the first chunk from a gold record (0 if not in top-k).

Answer checks (automatic, deterministic)
    answerable questions: the answer is not a refusal, every required fact appears
        in it, and it cites a chunk from a gold record.
    out-of-dataset questions: the answer is exactly the refusal sentence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rag import config
from rag.pipeline import RAGAnswer, RAGPipeline

EVAL_DIR = config.PROJECT_ROOT / "evaluation"
RESULTS_DIR = EVAL_DIR / "results"


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# --- Retrieval ----------------------------------------------------------------------
def evaluate_retrieval(pipeline: RAGPipeline, queries: dict, ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    max_k = max(ks)
    rows = []
    for item in queries["answerable"]:
        hits = pipeline.retrieve(item["query"], max_k)
        gold = set(item["gold_records"])
        first_rank = next((h.rank for h in hits if h.chunk.record_id in gold), None)
        rows.append(
            {
                "query": item["query"],
                "gold_records": item["gold_records"],
                "top1_record": hits[0].chunk.record_id,
                "top1_score": round(hits[0].score, 4),
                "gold_rank": first_rank,
            }
        )
    unanswerable = [
        {"query": q, "top1_score": round(pipeline.retrieve(q, 1)[0].score, 4)}
        for q in queries["unanswerable"]
    ]

    ranks = [r["gold_rank"] for r in rows]
    metrics = {f"hit@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    metrics["mrr"] = float(np.mean([1 / r if r else 0.0 for r in ranks]))
    answerable_scores = [r["top1_score"] for r in rows]
    unanswerable_scores = [u["top1_score"] for u in unanswerable]
    metrics.update(
        {
            "answerable_top1_min": min(answerable_scores),
            "answerable_top1_mean": float(np.mean(answerable_scores)),
            "unanswerable_top1_max": max(unanswerable_scores),
            "unanswerable_top1_mean": float(np.mean(unanswerable_scores)),
        }
    )
    return {"metrics": metrics, "answerable": rows, "unanswerable": unanswerable}


def threshold_table(result: dict, thresholds=(0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)) -> list[dict]:
    """How a similarity floor would split answerable vs unanswerable queries."""
    ans = [r["top1_score"] for r in result["answerable"]]
    una = [u["top1_score"] for u in result["unanswerable"]]
    return [
        {
            "threshold": t,
            "answerable_wrongly_blocked": sum(s < t for s in ans),
            "unanswerable_blocked_before_llm": sum(s < t for s in una),
            "answerable_total": len(ans),
            "unanswerable_total": len(una),
        }
        for t in thresholds
    ]


# --- Answers ---------------------------------------------------------------------------
def check_answer(test: dict, result: RAGAnswer) -> dict:
    """Automatic grounding check for one end-to-end test."""
    answer_lower = result.answer.lower()
    answer_compact = "".join(answer_lower.split())
    if test["type"] == "out_of_dataset":
        passed = result.status == "not_found"
        return {
            "passed": passed,
            "reason": "refused as expected" if passed else "answered a question the dataset cannot support",
        }

    if result.status != "answered":
        return {"passed": False, "reason": f"no answer (status={result.status})"}
    missing = [group[0] for group in test["required_facts"]
               if not any(alt.lower() in answer_lower or "".join(alt.lower().split()) in answer_compact
                          for alt in group)]
    gold = set(test["gold_records"])
    gold_retrieved = any(r.chunk.record_id in gold and r.sent_to_llm for r in result.retrieved)
    gold_cited = any(r.chunk.record_id in gold for r in result.cited_chunks)

    reasons = []
    if missing:
        reasons.append(f"missing fact(s): {', '.join(missing)}")
    if not gold_retrieved:
        reasons.append("gold record not retrieved")
    elif not gold_cited:
        reasons.append("gold record not cited")
    return {
        "passed": not reasons,
        "reason": "; ".join(reasons) or "correct facts, cites the gold record",
        "gold_retrieved": gold_retrieved,
        "gold_cited": gold_cited,
    }


def summarize_answer_eval(rows: list[dict]) -> dict:
    by_type: dict[str, list[bool]] = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row["check"]["passed"])
    summary = {t: {"passed": sum(v), "total": len(v)} for t, v in by_type.items()}
    summary["overall"] = {
        "passed": sum(r["check"]["passed"] for r in rows),
        "total": len(rows),
    }
    answered = [r for r in rows if r["result"]["status"] != "error"]
    summary["mean_latency_s"] = round(float(np.mean([r["result"]["latency_s"] for r in answered])), 2) if answered else None
    summary["errors"] = sum(r["result"]["status"] == "error" for r in rows)
    return summary
