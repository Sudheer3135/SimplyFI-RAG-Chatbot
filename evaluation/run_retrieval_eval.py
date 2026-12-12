"""Compare Sentence Transformers models on the retrieval benchmark and
calibrate the similarity floor. No LLM calls are made.

Writes evaluation/results/retrieval_eval.json, shown on the Evaluation page.

Usage:
    python evaluation/run_retrieval_eval.py
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.data_loader import UTD_FAQ_SCHEMA, load_builtin_dataset  # noqa: E402
from rag.evaluation import EVAL_DIR, RESULTS_DIR, evaluate_retrieval, load_json, threshold_table  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

CANDIDATE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "BAAI/bge-small-en-v1.5",
]


def main() -> None:
    queries = load_json(EVAL_DIR / "retrieval_queries.json")
    records, _ = load_builtin_dataset(save_processed=False)
    output = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}

    for model in CANDIDATE_MODELS:
        start = time.perf_counter()
        pipeline = RAGPipeline.from_records(records, UTD_FAQ_SCHEMA, "UT Dallas Student FAQ",
                                            embedding_model=model)
        result = evaluate_retrieval(pipeline, queries, ks=(1, 3, 4, 5))
        result["thresholds"] = threshold_table(result)
        result["seconds"] = round(time.perf_counter() - start, 1)
        output["models"][model] = result
        m = result["metrics"]
        print(
            f"{model:50s} hit@1={m['hit@1']:.3f} hit@3={m['hit@3']:.3f} hit@4={m['hit@4']:.3f} "
            f"hit@5={m['hit@5']:.3f} MRR={m['mrr']:.3f} | top1 answerable min={m['answerable_top1_min']:.3f} "
            f"unanswerable max={m['unanswerable_top1_max']:.3f}"
        )

    print(f"\nThreshold analysis for the selected model ({config.EMBEDDING_MODEL}):")
    for row in output["models"][config.EMBEDDING_MODEL]["thresholds"]:
        print(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "retrieval_eval.json"
    path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
