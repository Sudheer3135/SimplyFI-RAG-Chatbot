"""Evaluation page: retrieval accuracy and answer quality from real runs."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from rag import config
from rag.evaluation import EVAL_DIR, RESULTS_DIR, evaluate_retrieval, load_json
from ui.state import builtin_pipeline

TYPE_LABELS = {"factual": "Factual", "paraphrased": "Paraphrased", "out_of_dataset": "Out-of-dataset"}

st.title("Evaluation")
st.caption(
    "All numbers on this page come from real runs on the built-in UT Dallas FAQ dataset. "
    "The retrieval benchmark (32 paraphrased questions with known answering records, plus 12 "
    "unanswerable questions) is kept separate from the end-to-end test questions."
)

# --- Retrieval -----------------------------------------------------------------------------
st.header("1. Retrieval accuracy")
st.markdown(
    "**Hit@k** = share of questions whose answering record is among the top-k retrieved chunks. "
    "**MRR** = mean reciprocal rank of the first answering record."
)

retrieval_path = RESULTS_DIR / "retrieval_eval.json"
if retrieval_path.exists():
    stored = load_json(retrieval_path)
    rows = []
    for model, result in stored["models"].items():
        m = result["metrics"]
        rows.append({
            "Embedding model": model.split("/")[-1] + (" (selected)" if model == config.EMBEDDING_MODEL else ""),
            "Hit@1": m["hit@1"], "Hit@3": m["hit@3"], "Hit@4": m["hit@4"], "Hit@5": m["hit@5"],
            "MRR": m["mrr"],
            "Lowest top-1 score (answerable)": m["answerable_top1_min"],
            "Highest top-1 score (unanswerable)": m["unanswerable_top1_max"],
        })
    st.subheader("Embedding model comparison")
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption(f"From `evaluation/run_retrieval_eval.py`, run {stored['generated_at']} (UTC).")

    selected = stored["models"].get(config.EMBEDDING_MODEL)
    if selected:
        st.subheader("Can a similarity score alone detect unanswerable questions?")
        scores = pd.DataFrame(
            [{"Question type": "Answerable", "Top-1 similarity": r["top1_score"], "Question": r["query"]}
             for r in selected["answerable"]]
            + [{"Question type": "Unanswerable", "Top-1 similarity": u["top1_score"], "Question": u["query"]}
               for u in selected["unanswerable"]]
        )
        points = alt.Chart(scores).mark_circle(size=90, opacity=0.75).encode(
            x=alt.X("Top-1 similarity:Q", scale=alt.Scale(domain=[0, 1]), title="Top-1 cosine similarity"),
            y=alt.Y("Question type:N", title=None),
            color=alt.Color("Question type:N", legend=None),
            tooltip=["Question", alt.Tooltip("Top-1 similarity:Q", format=".3f")],
        )
        floor = alt.Chart(pd.DataFrame({"x": [config.MIN_SIMILARITY]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(x=alt.X("x:Q", title="Top-1 cosine similarity"))
        st.altair_chart((points + floor).properties(height=160), width="stretch")
        st.markdown(
            f"The two groups overlap, so similarity cannot decide on its own whether the dataset "
            f"contains an answer. The dashed line is the similarity floor ({config.MIN_SIMILARITY}). "
            f"It only stops clearly unrelated questions before the LLM. Everything above it goes to "
            f"the LLM, which is instructed to refuse when the records do not contain the answer."
        )
        st.dataframe(
            pd.DataFrame(selected["thresholds"]).rename(columns={
                "threshold": "Floor", "answerable_wrongly_blocked": "Answerable blocked",
                "unanswerable_blocked_before_llm": "Unanswerable blocked",
                "answerable_total": "Answerable total", "unanswerable_total": "Unanswerable total"}),
            hide_index=True,
        )
else:
    st.info("Run `python evaluation/run_retrieval_eval.py` to create the embedding model comparison.")

with st.expander("Re-run the retrieval benchmark on the current index (no LLM calls)"):
    k = st.slider("k", 1, 10, config.TOP_K)
    if st.button("Run benchmark"):
        pipeline, _ = builtin_pipeline()
        live = evaluate_retrieval(pipeline, load_json(EVAL_DIR / "retrieval_queries.json"), ks=(1, k))
        cols = st.columns(3)
        cols[0].metric("Hit@1", f"{live['metrics']['hit@1']:.3f}")
        cols[1].metric(f"Hit@{k}", f"{live['metrics'][f'hit@{k}']:.3f}")
        cols[2].metric("MRR", f"{live['metrics']['mrr']:.3f}")
        st.dataframe(pd.DataFrame(live["answerable"]), hide_index=True, width="stretch")

# --- Answers -------------------------------------------------------------------------------
st.header("2. Answer quality")
answer_path = RESULTS_DIR / "answer_eval.json"
if not answer_path.exists():
    st.info("Run `python evaluation/run_answer_eval.py` (needs a Groq API key) to evaluate answers.")
    st.stop()

answers = load_json(answer_path)["runs"]
st.markdown(
    "Each test question was answered end to end (FAISS retrieval + Groq LLM). "
    "**Answerable** questions pass when the answer contains the expected facts and cites the record "
    "they come from. **Out-of-dataset** questions pass only when the chatbot replies exactly "
    f"*\"{config.NOT_FOUND_MESSAGE}\"*"
)
summary_rows = []
for model, run in answers.items():
    s = run["summary"]
    row = {"LLM": model}
    for t, label in TYPE_LABELS.items():
        row[label] = f"{s[t]['passed']}/{s[t]['total']}" if t in s else "–"
    row["Overall"] = f"{s['overall']['passed']}/{s['overall']['total']}"
    row["Mean latency (s)"] = s["mean_latency_s"]
    row["Run (UTC)"] = run["generated_at"]
    summary_rows.append(row)
st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

models = list(answers)
per_question = {}
for model in models:
    for row in answers[model]["rows"]:
        entry = per_question.setdefault(row["id"], {"ID": row["id"], "Type": TYPE_LABELS[row["type"]],
                                                    "Question": row["question"]})
        entry[model.split("/")[-1]] = "✅" if row["check"]["passed"] else "❌"
st.dataframe(pd.DataFrame(per_question.values()), hide_index=True, width="stretch",
             height=35 * (len(per_question) + 1) + 3)

chosen = st.selectbox("Show the answers given by", models)
for row in answers[chosen]["rows"]:
    mark = "✅" if row["check"]["passed"] else "❌"
    with st.expander(f"{mark} {row['id']} · {row['question']}"):
        st.markdown(f"**Expected:** {row['expected_answer']}".replace("$", "\\$"))
        st.markdown(f"**Actual:** {row['result']['answer']}".replace("$", "\\$"))
        st.caption(f"Check: {row['check']['reason']}")
        st.dataframe(pd.DataFrame(row["result"]["retrieved"]), hide_index=True, width="stretch")

st.caption("Full report with manual review: `docs/TEST_REPORT.md`.")
