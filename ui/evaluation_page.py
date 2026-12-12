"""Evaluation page: retrieval accuracy and answer quality from real runs."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from rag import config
from rag.evaluation import EVAL_DIR, RESULTS_DIR, evaluate_retrieval, load_json
from ui import theme
from ui.state import builtin_pipeline

TYPE_LABELS = {"factual": "Factual", "paraphrased": "Paraphrased", "out_of_dataset": "Out-of-dataset"}

theme.inject_css()

retrieval_path = RESULTS_DIR / "retrieval_eval.json"
answer_path = RESULTS_DIR / "answer_eval.json"
retrieval = load_json(retrieval_path) if retrieval_path.exists() else None
answers = load_json(answer_path)["runs"] if answer_path.exists() else None
selected = retrieval["models"].get(config.EMBEDDING_MODEL) if retrieval else None

theme.hero(
    "Evaluation",
    "Retrieval accuracy & answer quality",
    "Every number on this page comes from a real run on the built-in UT Dallas FAQ dataset. "
    "The retrieval benchmark (32 paraphrased questions + 12 unanswerable ones) is kept separate "
    "from the 24 end-to-end test questions.",
    [f"Embedding: {config.EMBEDDING_MODEL.split('/')[-1]}", f"top-k = {config.TOP_K}",
     f"similarity floor = {config.MIN_SIMILARITY}"] + ([f"{len(answers)} LLMs compared"] if answers else []),
)

# --- Headline metrics ------------------------------------------------------------------------
cols = st.columns(4)
if selected:
    m = selected["metrics"]
    cols[0].metric("Retrieval Hit@1", f"{m['hit@1']:.1%}", help="Answering record ranked first.", border=True)
    cols[1].metric(f"Retrieval Hit@{config.TOP_K}", f"{m[f'hit@{config.TOP_K}']:.0%}",
                   help="Answering record among the chunks sent to the LLM.", border=True)
if answers:
    primary = answers.get(config.DEFAULT_LLM_MODEL) or next(iter(answers.values()))
    s = primary["summary"]
    ood = s.get("out_of_dataset", {"passed": 0, "total": 0})
    cols[2].metric("End-to-end tests passed", f"{s['overall']['passed']}/{s['overall']['total']}",
                   help=f"{config.DEFAULT_LLM_MODEL}, automatic check + manual review.", border=True)
    cols[3].metric("Out-of-dataset refused", f"{ood['passed']}/{ood['total']}",
                   help="Replied exactly with the not-found sentence.", border=True)

tab_retrieval, tab_answers, tab_method = st.tabs(
    [":material/travel_explore: Retrieval", ":material/fact_check: Answer quality", ":material/menu_book: Method"]
)

# --- Retrieval -------------------------------------------------------------------------------
with tab_retrieval:
    if not retrieval:
        st.info("Run `python evaluation/run_retrieval_eval.py` to create the retrieval results.")
    else:
        st.subheader("Embedding model comparison")
        rows = []
        for model, result in retrieval["models"].items():
            m = result["metrics"]
            rows.append({
                "Embedding model": model.split("/")[-1] + ("  ✓ selected" if model == config.EMBEDDING_MODEL else ""),
                "Hit@1": m["hit@1"], "Hit@3": m["hit@3"], "Hit@4": m["hit@4"], "MRR": m["mrr"],
            })
        pct = st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Hit@1": pct, "Hit@3": pct, "Hit@4": pct, "MRR": pct})
        st.caption("**Hit@k** = share of questions whose answering record is among the top-k chunks. "
                   f"**MRR** = mean reciprocal rank of the first answering record. Run {retrieval['generated_at']} UTC.")

        if selected:
            st.subheader("Can similarity alone detect unanswerable questions?")
            scores = pd.DataFrame(
                [{"Question type": "Answerable", "Top-1 similarity": r["top1_score"], "Question": r["query"]}
                 for r in selected["answerable"]]
                + [{"Question type": "Unanswerable", "Top-1 similarity": u["top1_score"], "Question": u["query"]}
                   for u in selected["unanswerable"]]
            )
            x = alt.X("Top-1 similarity:Q", scale=alt.Scale(domain=[0, 1]), title="Top-1 cosine similarity")
            points = alt.Chart(scores).mark_circle(size=110, opacity=0.8).encode(
                x=x,
                y=alt.Y("Question type:N", title=None),
                color=alt.Color("Question type:N", legend=None,
                                scale=alt.Scale(range=["#4F46E5", "#F59E0B"])),
                tooltip=["Question", alt.Tooltip("Top-1 similarity:Q", format=".3f")],
            )
            floor = alt.Chart(pd.DataFrame({"Top-1 similarity": [config.MIN_SIMILARITY]})).mark_rule(
                strokeDash=[5, 4], color="#64748B", strokeWidth=1.5).encode(x=x)
            label = alt.Chart(pd.DataFrame({"Top-1 similarity": [config.MIN_SIMILARITY], "t": ["floor"]})).mark_text(
                align="left", dx=5, dy=-62, color="#64748B", fontSize=11).encode(x=x, text="t:N")
            st.altair_chart((points + floor + label).properties(height=170), width="stretch")
            st.markdown(
                "The two groups **overlap**, so a similarity score cannot decide on its own whether the "
                f"dataset contains an answer. The floor ({config.MIN_SIMILARITY}) only stops clearly unrelated "
                "questions before the LLM; everything above it goes to the LLM, which is instructed to refuse "
                "when the records do not contain the answer."
            )
            with st.expander("Threshold calibration table", icon=":material/tune:"):
                st.dataframe(
                    pd.DataFrame(selected["thresholds"]).rename(columns={
                        "threshold": "Floor", "answerable_wrongly_blocked": "Answerable blocked",
                        "unanswerable_blocked_before_llm": "Unanswerable blocked",
                        "answerable_total": "Answerable total", "unanswerable_total": "Unanswerable total"}),
                    hide_index=True, width="stretch",
                )

        with st.expander("Re-run the retrieval benchmark on the current index (no LLM calls)",
                         icon=":material/replay:"):
            k = st.slider("k", 1, 10, config.TOP_K)
            if st.button("Run benchmark", icon=":material/play_arrow:"):
                pipeline, _ = builtin_pipeline()
                live = evaluate_retrieval(pipeline, load_json(EVAL_DIR / "retrieval_queries.json"), ks=(1, k))
                c = st.columns(3)
                c[0].metric("Hit@1", f"{live['metrics']['hit@1']:.3f}", border=True)
                c[1].metric(f"Hit@{k}", f"{live['metrics'][f'hit@{k}']:.3f}", border=True)
                c[2].metric("MRR", f"{live['metrics']['mrr']:.3f}", border=True)
                st.dataframe(pd.DataFrame(live["answerable"]), hide_index=True, width="stretch")

# --- Answers ---------------------------------------------------------------------------------
with tab_answers:
    if not answers:
        st.info("Run `python evaluation/run_answer_eval.py` (needs a Groq API key) to evaluate answers.")
    else:
        st.subheader("Results per LLM")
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

        st.subheader("Per question")
        models = list(answers)
        per_question = {}
        for model in models:
            for row in answers[model]["rows"]:
                entry = per_question.setdefault(row["id"], {"ID": row["id"], "Type": TYPE_LABELS[row["type"]],
                                                            "Question": row["question"]})
                entry[model.split("/")[-1]] = "✅ pass" if row["check"]["passed"] else "❌ fail"
        st.dataframe(pd.DataFrame(per_question.values()), hide_index=True, width="stretch",
                     height=35 * (len(per_question) + 1) + 3)

        st.subheader("Read the answers")
        chosen = st.segmented_control("Model", models, default=models[0], required=True,
                                      format_func=lambda m: m.split("/")[-1])
        for row in answers[chosen]["rows"]:
            mark = "✅" if row["check"]["passed"] else "❌"
            with st.expander(f"{mark} {row['id']} · {row['question']}"):
                st.markdown(f"**Expected:** {row['expected_answer']}".replace("$", "\\$"))
                st.markdown("**Actual:** " + theme.answer_html(row["result"]["answer"]), unsafe_allow_html=True)
                st.caption(f"Automatic check: {row['check']['reason']}")
                st.dataframe(pd.DataFrame(row["result"]["retrieved"]), hide_index=True, width="stretch")

# --- Method ----------------------------------------------------------------------------------
with tab_method:
    st.markdown(f"""
**Retrieval benchmark** (`evaluation/retrieval_queries.json`): 32 questions reworded from dataset
entries, each with the record(s) that answer it, plus 12 questions the dataset cannot answer. It
was used to compare embedding models and to calibrate the similarity floor.

**End-to-end tests** (`evaluation/test_questions.json`): 24 questions (8 factual, 8 paraphrased,
8 out-of-dataset) answered by the full pipeline through the real Groq API.

- *Answerable questions* pass when the answer contains every required fact, the answering record was
  sent to the LLM, and the answer cites it.
- *Out-of-dataset questions* pass only when the reply is exactly
  "{config.NOT_FOUND_MESSAGE}"

Every answer was also **reviewed manually** against its records. The full report, including the
first run's failures and how they were fixed, is in `docs/TEST_REPORT.md`.
""")
