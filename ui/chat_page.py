"""Chat page: ask questions, see grounded answers, sources and similarity scores."""

from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from rag import config
from rag.data_loader import DatasetSchema, clean_dataset, read_csv
from rag.pipeline import RAGAnswer, RAGPipeline
from ui.state import BUILTIN_DATASET_NAME, active_dataset, available_models, groq_api_key, groq_llm

MAX_UPLOAD_ROWS = 5000
EXAMPLE_QUESTIONS = [
    "Where is the Parking Office located?",
    "Can I take my accommodated exam at 2:30 p.m.?",
    "Does marrying a Texas resident make me a Texas resident?",
    "Who is the president of UT Dallas?",
]

st.session_state.setdefault("messages", [])
st.session_state.setdefault("dataset_choice", "builtin")


def escape_markdown(text: str) -> str:
    # "$" would otherwise start LaTeX math in Streamlit markdown.
    return text.replace("$", "\\$")


def format_answer(text: str) -> str:
    # Put a space before citation tags glued to the previous word: "word[S1]" -> "word [S1]".
    return escape_markdown(re.sub(r"(?<=[^\s\]])\[S(\d+)\]", r" [S\1]", text))


# --- Sidebar -----------------------------------------------------------------------------
def sidebar_llm() -> tuple[str | None, str | None]:
    st.sidebar.subheader("Language model (Groq)")
    api_key = groq_api_key()
    if not api_key:
        st.sidebar.text_input(
            "Groq API key", type="password", key="groq_api_key_input",
            help="Kept only in this browser session. Or set GROQ_API_KEY in a .env file.",
        )
        api_key = groq_api_key()
    if not api_key:
        st.sidebar.warning("Add a Groq API key to generate answers.")
        return None, None

    models, error = available_models(api_key)
    if error:
        st.sidebar.error(error)
        return api_key, None
    if not models:
        st.sidebar.error("None of the configured models is currently served by Groq.")
        return api_key, None
    model = st.sidebar.selectbox("Model", models, help="Open-weight models currently served by Groq.")
    return api_key, model


def sidebar_retrieval() -> tuple[int, float]:
    st.sidebar.subheader("Retrieval")
    top_k = st.sidebar.slider("Top-k records", 1, 10, config.TOP_K,
                              help="How many of the most similar chunks are retrieved from FAISS.")
    min_similarity = st.sidebar.slider(
        "Similarity floor", 0.0, 0.8, config.MIN_SIMILARITY, 0.05,
        help="Chunks below this cosine similarity are not sent to the LLM. "
             "If none reach it, the chatbot refuses without calling the LLM.",
    )
    return top_k, min_similarity


def sidebar_dataset() -> None:
    st.sidebar.subheader("Dataset")
    choice = st.sidebar.radio(
        "Answer from", ["builtin", "upload"],
        format_func=lambda c: f"Built-in: {BUILTIN_DATASET_NAME}" if c == "builtin" else "Upload your own CSV",
        key="dataset_choice", label_visibility="collapsed",
    )
    if choice == "upload":
        upload_form()


def upload_form() -> None:
    file = st.sidebar.file_uploader("CSV file", type=["csv"])
    if file is None:
        return
    raw = read_csv(file)
    if len(raw) > MAX_UPLOAD_ROWS:
        st.sidebar.error(f"Please upload at most {MAX_UPLOAD_ROWS:,} rows (this file has {len(raw):,}).")
        return
    columns = list(raw.columns)
    text_like = [c for c in columns if raw[c].dropna().astype(str).str.len().mean() > 20] or columns[:1]
    none = "(none)"
    with st.sidebar.form("upload_schema"):
        st.caption(f"{file.name}: {len(raw):,} rows, {len(columns)} columns")
        content_cols = st.multiselect("Text column(s) to answer from", columns, default=text_like[-1:])
        title_col = st.selectbox("Title / question column", [none] + columns)
        category_col = st.selectbox("Category column", [none] + columns)
        source_col = st.selectbox("Source / URL column", [none] + columns)
        submitted = st.form_submit_button("Build index", type="primary")
    if not submitted:
        return
    if not content_cols:
        st.sidebar.error("Choose at least one text column.")
        return

    schema = DatasetSchema(
        content_columns=tuple(content_cols),
        title_column=None if title_col == none else title_col,
        category_column=None if category_col == none else category_col,
        source_column=None if source_col == none else source_col,
        title_label=title_col if title_col != none else "Title",
        content_label=content_cols[0] if len(content_cols) == 1 else "Content",
    )
    try:
        with st.spinner("Cleaning the data and building a new FAISS index…"):
            records, report = clean_dataset(raw, schema)
            pipeline = RAGPipeline.from_records(records, schema, file.name)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return
    st.session_state["custom_dataset"] = {"pipeline": pipeline, "report": report.as_dict()}
    st.sidebar.success(f"Indexed {report.rows_kept} records ({pipeline.store.metadata['chunks']} chunks).")


def sidebar_dataset_info(pipeline: RAGPipeline, report: dict) -> None:
    meta = pipeline.store.metadata
    with st.sidebar.expander("Dataset & index details"):
        st.markdown(
            f"- **Records loaded:** {report['rows_loaded']}\n"
            f"- **Dropped (missing text):** {report['rows_missing_content']}\n"
            f"- **Dropped (duplicates):** {report['rows_duplicate']}\n"
            f"- **Records indexed:** {report['rows_kept']}\n"
            f"- **Chunks in FAISS:** {meta['chunks']} × {meta['dimension']} dims\n"
            f"- **Embedding model:** `{meta['embedding_model'].split('/')[-1]}`"
        )


# --- Answer rendering -----------------------------------------------------------------------
def render_answer(result: RAGAnswer) -> None:
    if result.status == "error":
        st.error(result.answer)
        return

    st.markdown(format_answer(result.answer))
    if result.status == "not_found":
        if result.refusal_stage == "retrieval":
            st.caption("No dataset record reached the similarity floor, so the LLM was not called.")
        else:
            st.caption("The LLM read the retrieved records and found that they do not contain the answer.")
    elif result.uncited:
        st.warning("The model did not cite a record for this answer. Check it against the retrieved records below.")

    if result.cited_chunks:
        st.markdown("**Sources**")
        for item in result.cited_chunks:
            c = item.chunk
            link = f" · [source page]({c.source})" if c.source.startswith("http") else ""
            title = f" — *{escape_markdown(c.title)}*" if c.title else ""
            category = f" · {escape_markdown(c.category)}" if c.category != "Uncategorized" else ""
            st.markdown(f"`S{item.tag}` Record #{c.record_id}{category}{title}{link}")

    with st.expander(f"Retrieved records and similarity scores (top {len(result.retrieved)})"):
        st.caption(
            "Score = cosine similarity between the question and the record embedding "
            "(higher = closer in meaning). It measures topical similarity, not the probability "
            "that the record answers the question."
        )
        table = pd.DataFrame(
            [
                {
                    "Rank": r.rank,
                    "Tag": f"S{r.tag}" if r.tag else "–",
                    "Record": r.chunk.record_id,
                    "Part": f"{r.chunk.part}/{r.chunk.parts}",
                    "Similarity": round(r.score, 3),
                    "Sent to LLM": r.sent_to_llm,
                    "Cited": r.cited,
                    "Question / title": r.chunk.title,
                }
                for r in result.retrieved
            ]
        )
        st.dataframe(table, hide_index=True, width="stretch")
        with st.container(height=260):
            for r in result.retrieved:
                st.markdown(f"**#{r.rank} · Record {r.chunk.record_id}** (similarity {r.score:.3f})")
                st.text(r.chunk.text)

    if result.model and result.refusal_stage != "retrieval":
        st.caption(f"{result.model} · {result.latency_s:.1f} s")


# --- Page -----------------------------------------------------------------------------
api_key, model = sidebar_llm()
top_k, min_similarity = sidebar_retrieval()
sidebar_dataset()
pipeline, report = active_dataset()

st.title("RAG Dataset Chatbot")

if pipeline is None:
    st.info("Upload a CSV file in the sidebar and click **Build index** to chat with your own dataset.")
    st.stop()

sidebar_dataset_info(pipeline, report)
st.sidebar.divider()
if st.sidebar.button("Clear conversation", width="stretch"):
    st.session_state.messages = []
st.sidebar.caption(
    "Each question is answered independently from the retrieved records. "
    "Earlier messages are shown for reference only and are never sent to the LLM."
)

# A different dataset makes earlier answers misleading: start a fresh conversation.
if st.session_state.get("active_fingerprint") != pipeline.fingerprint:
    if st.session_state.get("active_fingerprint") is not None:
        st.session_state.messages = []
        st.toast(f"Switched to dataset: {pipeline.dataset_name}")
    st.session_state.active_fingerprint = pipeline.fingerprint

st.caption(
    f"Answers come only from the **{pipeline.dataset_name}** dataset "
    f"({report['rows_kept']} records). If the dataset does not contain the answer, the chatbot says: "
    f"*\"{config.NOT_FOUND_MESSAGE}\"*"
)

if not st.session_state.messages and pipeline.dataset_name == BUILTIN_DATASET_NAME:
    st.markdown("**Try a question:**")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, example in zip(columns, EXAMPLE_QUESTIONS):
        if column.button(example, width="stretch"):
            st.session_state.pending_question = example

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(escape_markdown(message["content"]))
        else:
            render_answer(message["result"])

typed = st.chat_input("Ask a question about the dataset…", disabled=model is None)
question = typed or st.session_state.pop("pending_question", None)

if question and model is None:
    st.warning("Configure a Groq API key and model in the sidebar first.")
elif question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(escape_markdown(question))
    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating a grounded answer…"):
            result = pipeline.answer(question, groq_llm(api_key), model=model,
                                     top_k=top_k, min_similarity=min_similarity)
        render_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
