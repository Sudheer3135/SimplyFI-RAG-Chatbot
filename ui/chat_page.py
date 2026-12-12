"""Chat page: ask questions, see grounded answers, sources and similarity scores."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import streamlit as st

from rag import config
from rag.data_loader import DatasetSchema, clean_dataset, read_csv, suggest_schema
from rag.pipeline import RAGAnswer, RAGPipeline
from ui import theme
from ui.state import BUILTIN_DATASET_NAME, active_dataset, available_models, code_version, groq_api_key, groq_llm

MAX_UPLOAD_ROWS = 5000
MAX_TEXT_TABS = 8
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/smart_toy:"

# (icon, question, hint). The last one is deliberately not answerable from the dataset.
EXAMPLE_QUESTIONS = [
    (":material/local_parking:", "Where is the Parking Office located?", "Factual"),
    (":material/edit_note:", "Can I start my accommodated exam at 2:30 p.m.?", "Paraphrased"),
    (":material/home_work:", "Does marrying a Texas resident make me a Texas resident?", "Paraphrased"),
    (":material/help:", "Who is the president of UT Dallas?", "Not in the dataset"),
]

st.session_state.setdefault("messages", [])
# Answers stored before a code update are objects of the old classes: start afresh.
if st.session_state.get("code_version") != code_version():
    st.session_state.messages = []
    st.session_state.code_version = code_version()
st.session_state.setdefault("dataset_choice", "builtin")


def escape_markdown(text: str) -> str:
    # "$" would otherwise start LaTeX math in Streamlit markdown.
    return text.replace("$", "\\$")


# --- Sidebar -----------------------------------------------------------------------------
def sidebar_llm() -> tuple[str | None, str | None]:
    st.sidebar.subheader("Language model", divider=False)
    api_key = groq_api_key()
    if not api_key:
        theme.sidebar_status(False, "Groq API key missing")
        st.sidebar.text_input(
            "Groq API key", type="password", key="groq_api_key_input",
            help="Kept only in this browser session. Or set GROQ_API_KEY in a .env file.",
        )
        api_key = groq_api_key()
        if not api_key:
            return None, None

    models, error = available_models(api_key)
    if error or not models:
        theme.sidebar_status(False, "Groq unavailable")
        st.sidebar.error(error or "None of the configured models is currently served by Groq.")
        return api_key, None
    theme.sidebar_status(True, f"Connected to Groq · {len(models)} models")
    model = st.sidebar.selectbox("Model", models, help="Open-weight models currently served by Groq.",
                                 label_visibility="collapsed")
    return api_key, model


def sidebar_dataset() -> None:
    st.sidebar.subheader("Dataset", divider=False)
    choice = st.sidebar.segmented_control(
        "Answer from", ["builtin", "upload"], key="dataset_choice", required=True,
        format_func=lambda c: "Built-in FAQ" if c == "builtin" else "Upload CSV",
        label_visibility="collapsed", width="stretch",
    )
    if choice == "upload":
        upload_form()


def sidebar_retrieval() -> tuple[int, float, int]:
    with st.sidebar.expander("Retrieval settings", icon=":material/tune:"):
        top_k = st.slider("Top-k records", 1, 10, config.TOP_K,
                          help="How many of the most similar chunks are retrieved from FAISS.")
        uploaded = st.session_state.get("dataset_choice") == "upload"
        min_similarity = st.slider(
            "Similarity floor", 0.0, 0.8,
            config.UPLOAD_MIN_SIMILARITY if uploaded else config.MIN_SIMILARITY, 0.05,
            help="Chunks below this cosine similarity are not sent to the LLM. "
                 "If none reach it, the chatbot refuses without calling the LLM. "
                 f"Default: {config.MIN_SIMILARITY} for the built-in FAQ (calibrated), "
                 f"{config.UPLOAD_MIN_SIMILARITY} for uploads (not calibrated).",
        )
        whole_max_words = 0
        if uploaded:
            whole = st.toggle(
                "Send small datasets whole", value=True,
                help=f"If the whole uploaded file is at most {config.UPLOAD_WHOLE_DATASET_MAX_WORDS:,} words "
                     "(e.g. one CV or a short candidate list), every record is sent to the LLM, so questions "
                     "about the whole file (a summary, “who has the most…”, a complete list) are answered "
                     "from all of it. Larger files use the top-k records.",
            )
            whole_max_words = config.UPLOAD_WHOLE_DATASET_MAX_WORDS if whole else 0
            st.caption("Uploads use hybrid search: FAISS semantic search plus keyword (BM25) matching.")
    return top_k, min_similarity, whole_max_words


def upload_form() -> None:
    """Upload a CSV and index it straight away; column roles can be adjusted afterwards."""
    file = st.sidebar.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    custom = st.session_state.get("custom_dataset")
    if custom and custom.get("version") != code_version():
        custom = None  # built by older code; it is discarded by active_dataset()
    if file is None:
        if custom:
            st.sidebar.caption(f"Using **{custom['name']}**. Upload another CSV to replace it.")
        else:
            st.sidebar.caption("Upload any CSV with text columns, e.g. "
                               "`data/sample_upload/boise_state_faq.csv`. It is indexed automatically.")
        return

    data = file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    try:
        raw = read_csv(io.BytesIO(data))
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        st.sidebar.error(f"Could not read {file.name} as a CSV file: {exc}")
        return
    if raw.empty:
        st.sidebar.error(f"{file.name} has a header row but no data rows.")
        return
    if len(raw) > MAX_UPLOAD_ROWS:
        st.sidebar.error(f"Please upload at most {MAX_UPLOAD_ROWS:,} rows (this file has {len(raw):,}).")
        return

    columns = list(raw.columns)
    guess = suggest_schema(raw)
    none = "(none)"

    def pick(label: str, guessed: str | None, role: str) -> str | None:
        options = [none] + columns
        value = st.selectbox(label, options, index=options.index(guessed or none), key=f"{role}_{digest}")
        return None if value == none else value

    # Widget keys include the file hash, so a new file starts from fresh guesses.
    with st.sidebar.expander("Columns used", icon=":material/view_column:"):
        content_cols = st.multiselect("Searchable column(s)", columns, default=list(guess.content_columns),
                                      key=f"content_{digest}",
                                      help="Every selected column is indexed as “column: value” lines.")
        title_col = pick("Title / name column", guess.title_column, "title")
        category_col = pick("Category column", guess.category_column, "category")
        source_col = pick("Source / URL column", guess.source_column, "source")
    if not content_cols:
        st.sidebar.error("Choose at least one searchable column under *Columns used*.")
        return

    schema = DatasetSchema(
        content_columns=tuple(content_cols),
        title_column=title_col,
        category_column=category_col,
        source_column=source_col,
        title_label=title_col or "Title",
        content_label=content_cols[0] if len(content_cols) == 1 else "",
    )
    build_key = (digest, schema, code_version())
    if custom and custom["key"] == build_key:
        st.sidebar.success(f"**{file.name}** is indexed: {custom['report']['rows_kept']} records, "
                           f"{custom['pipeline'].store.metadata['chunks']} chunks.", icon=":material/check_circle:")
        return
    try:
        with st.sidebar:
            with st.spinner(f"Indexing {file.name}…"):
                records, report = clean_dataset(raw, schema)
                pipeline = RAGPipeline.from_records(records, schema, file.name, hybrid=True)
    except ValueError as exc:
        st.sidebar.error(str(exc))
        return
    st.session_state["custom_dataset"] = {
        "pipeline": pipeline, "report": report.as_dict(), "key": build_key, "name": file.name,
        "version": code_version(),
        "columns": ([title_col] if title_col else []) + list(content_cols),
    }
    st.sidebar.success(f"**{file.name}** is indexed: {report.rows_kept} records, "
                       f"{pipeline.store.metadata['chunks']} chunks.", icon=":material/check_circle:")


def sidebar_dataset_info(pipeline: RAGPipeline, report: dict) -> None:
    meta = pipeline.store.metadata
    with st.sidebar.expander("Dataset & index details", icon=":material/dataset:"):
        st.markdown(
            f"- **Records loaded:** {report['rows_loaded']}\n"
            f"- **Dropped (missing text):** {report['rows_missing_content']}\n"
            f"- **Dropped (duplicates):** {report['rows_duplicate']}\n"
            f"- **Records indexed:** {report['rows_kept']}\n"
            f"- **Chunks in FAISS:** {meta['chunks']} × {meta['dimension']} dims\n"
            f"- **Embedding model:** `{meta['embedding_model'].split('/')[-1]}`"
        )


# --- Answer rendering -----------------------------------------------------------------------
def render_status(result: RAGAnswer) -> None:
    if result.status == "answered":
        n = len(result.cited_chunks)
        if n:
            st.badge(f"Grounded · {n} source{'s' if n > 1 else ''}", icon=":material/verified:", color="green")
        else:
            st.badge("Answered without a citation", icon=":material/warning:", color="orange")
    elif result.status == "not_found":
        st.badge("Not in the dataset", icon=":material/block:", color="orange")
    else:
        st.badge("Error", icon=":material/error:", color="red")


def render_answer(result: RAGAnswer) -> None:
    render_status(result)
    if result.status == "error":
        st.error(result.answer)
        return

    st.markdown(theme.answer_html(result.answer), unsafe_allow_html=True)
    if result.status == "not_found":
        if result.refusal_stage == "retrieval":
            st.caption("No dataset record was similar enough to the question, so the LLM was not called.")
        else:
            st.caption(f"The LLM read the {sum(r.sent_to_llm for r in result.retrieved)} retrieved records "
                       "and found that none of them contains the answer.")
    elif result.whole_dataset:
        st.caption(f"The dataset is small, so all {len(result.retrieved)} of its chunks were sent to the LLM.")
    if result.uncited:
        st.warning("The model did not cite a record for this answer. Check it against the retrieved records below.")

    if result.cited_chunks:
        theme.source_cards([
            {"tag": r.tag, "record_id": r.chunk.record_id,
             "category": "" if r.chunk.category == "Uncategorized" else r.chunk.category,
             "title": r.chunk.title, "url": r.chunk.source}
            for r in result.cited_chunks
        ])

    with st.expander("How this answer was found", icon=":material/manage_search:"):
        hybrid = any(r.keyword_score > 0 for r in result.retrieved) or result.whole_dataset
        if result.whole_dataset:
            rule = "Because the dataset is small, every chunk was sent to the LLM, ranked by relevance."
        else:
            rule = (f"Records below the floor of {result.min_similarity:.2f} are not sent to the LLM"
                    + (" unless they share a distinctive keyword with the question." if hybrid else "."))
        st.caption(
            "Similarity is the cosine similarity between the question and each record's embedding "
            f"(0–1, higher = closer in meaning). {rule} Similarity measures topical closeness, not the "
            "probability that a record answers the question."
        )
        table = pd.DataFrame(
            [
                {
                    "Tag": f"S{r.tag}" if r.tag else "–",
                    "Record": r.chunk.record_id,
                    "Question / title": r.chunk.title or r.chunk.text[:80],
                    "Similarity": max(r.score, 0.0),
                    **({"Keyword match": r.keyword_score > 0} if hybrid else {}),
                    "Sent to LLM": r.sent_to_llm,
                    "Cited": r.cited,
                }
                for r in result.retrieved
            ]
        )
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "Tag": st.column_config.TextColumn(width="small"),
                "Record": st.column_config.NumberColumn(width="small", format="#%d"),
                "Question / title": st.column_config.TextColumn(width="medium"),
                "Similarity": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                "Keyword match": st.column_config.CheckboxColumn(
                    width="small", help="Shares a distinctive word with the question (BM25, uploads only)."),
                "Sent to LLM": st.column_config.CheckboxColumn(width="small"),
                "Cited": st.column_config.CheckboxColumn(width="small"),
            },
        )
        shown = result.retrieved[:MAX_TEXT_TABS]
        if len(result.retrieved) > len(shown):
            st.caption(f"Full text of the {len(shown)} most relevant chunks:")
        tabs = st.tabs([f"#{r.rank} · Record {r.chunk.record_id}" for r in shown])
        for tab, r in zip(tabs, shown):
            with tab:
                st.text(r.chunk.text)

    if result.fallback_from:
        st.caption(f"{result.fallback_from} had reached its Groq rate limit, so {result.model} answered instead.")
    meta = []
    if result.refusal_stage == "retrieval":
        meta.append("no LLM call")
    elif result.model:
        meta += [result.model, f"{result.latency_s:.1f} s"]
    meta.append(f"all {len(result.retrieved)} chunks" if result.whole_dataset else f"top-{len(result.retrieved)}")
    st.markdown(f'<div class="meta">{" · ".join(theme.esc(m) for m in meta)}</div>', unsafe_allow_html=True)


def render_empty_state(pipeline: RAGPipeline) -> None:
    theme.steps([
        ("Retrieve", f"Your question is embedded and matched against {pipeline.store.metadata['chunks']} "
                     "dataset chunks with FAISS semantic search."),
        ("Ground", "Only the closest records are sent to the LLM, with strict instructions to use "
                   "nothing else."),
        ("Cite", "Every answer cites the records it came from. If none contains the answer, the "
                 "chatbot says so."),
    ])
    if pipeline.dataset_name != BUILTIN_DATASET_NAME:
        custom = st.session_state.get("custom_dataset") or {}
        cols = ", ".join(f"`{c}`" for c in custom.get("columns", []))
        st.info(f"Answering from your upload **{pipeline.dataset_name}**. Searchable columns: {cols}. "
                "Change them under *Columns used* in the sidebar.", icon=":material/upload_file:")
        return
    theme.section_label("Try a question")
    with st.container(key="examples"):
        rows = [EXAMPLE_QUESTIONS[:2], EXAMPLE_QUESTIONS[2:]]
        for row in rows:
            cols = st.columns(2)
            for col, (icon, question, hint) in zip(cols, row):
                if col.button(question, icon=icon, help=hint, width="stretch"):
                    st.session_state.pending_question = question
    st.caption("The last example is not covered by the dataset. Try it to see the chatbot refuse to guess.")


# --- Page -----------------------------------------------------------------------------
theme.inject_css()
api_key, model = sidebar_llm()
sidebar_dataset()
top_k, min_similarity, whole_max_words = sidebar_retrieval()
pipeline, report = active_dataset()

if pipeline is None:
    theme.hero("Upload a dataset", "RAG Dataset Chatbot",
               "Upload a CSV file in the sidebar. It is indexed automatically, then you can ask questions about it.",
               ["CSV upload", "FAISS index", "Grounded answers"])
    st.stop()

sidebar_dataset_info(pipeline, report)
st.sidebar.divider()
if st.sidebar.button("New conversation", icon=":material/add_comment:", width="stretch"):
    st.session_state.messages = []
st.sidebar.caption(
    "Each question is answered independently from the retrieved records. Earlier messages are shown "
    "for reference only and are never sent to the LLM."
)

# A different dataset makes earlier answers misleading: start a fresh conversation.
if st.session_state.get("active_fingerprint") != pipeline.fingerprint:
    if st.session_state.get("active_fingerprint") is not None:
        st.session_state.messages = []
        st.toast(f"Switched to dataset: {pipeline.dataset_name}", icon=":material/swap_horiz:")
    st.session_state.active_fingerprint = pipeline.fingerprint

meta = pipeline.store.metadata
theme.hero(
    "Retrieval-Augmented Generation",
    "RAG Dataset Chatbot",
    f"Answers questions using only the <b>{theme.esc(pipeline.dataset_name)}</b> dataset, with citations. "
    f"If the dataset doesn't contain the answer, it replies: "
    f"<i>“{theme.esc(config.NOT_FOUND_MESSAGE)}”</i>",
    [
        f"{report['rows_kept']} records indexed",
        f"{meta['chunks']} chunks · FAISS",
        meta["embedding_model"].split("/")[-1],
        model or "No LLM configured",
    ],
    compact=bool(st.session_state.messages),
)

if not st.session_state.messages:
    render_empty_state(pipeline)

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else BOT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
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
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(escape_markdown(question))
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Searching the dataset and generating a grounded answer…"):
            options = dict(top_k=top_k, min_similarity=min_similarity, whole_dataset_max_words=whole_max_words)
            result = pipeline.answer(question, groq_llm(api_key), model=model, **options)
            # If the chosen model has reached its Groq rate limit, try the other model once
            # so the user still gets a grounded answer. The answer says which model was used.
            if result.rate_limited:
                for other in available_models(api_key)[0]:
                    if other == model:
                        continue
                    retry = pipeline.answer(question, groq_llm(api_key), model=other, **options)
                    if retry.status != "error":
                        retry.fallback_from = model
                        result = retry
                        break
        render_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})
    st.rerun()
