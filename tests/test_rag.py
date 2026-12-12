"""Unit tests for the offline pipeline stages and grounding logic.

They need no API key: generation is replaced by a stub so the tests check our
own code (prompting, citation mapping, refusal handling), not the LLM.
Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from rag import config
import io

from rag.data_loader import (
    UTD_FAQ_SCHEMA,
    DatasetSchema,
    clean_dataset,
    load_builtin_dataset,
    normalize_text,
    read_csv,
    suggest_schema,
)
from rag.documents import build_chunks, split_into_windows
from rag.keyword_index import KeywordIndex
from rag.llm import (
    rate_limit_message,
    GROUNDING_INSTRUCTION,
    SYSTEM_PROMPT,
    LLMResponse,
    extract_citations,
    is_not_found,
    normalize_answer,
)
from rag.pipeline import RAGPipeline
from rag.vector_store import FaissVectorStore

SCHEMA = DatasetSchema(content_columns=("a",), title_column="q", category_column="c", source_column="u",
                       title_label="Question", content_label="Answer")


# --- Stage 1: loading and cleaning ---------------------------------------------------------
def test_normalize_text_handles_line_endings_and_missing():
    assert normalize_text("  Hello\r\n\r\n\r\n world \t ok ") == "Hello\n\nworld ok"
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""


def test_clean_dataset_drops_missing_and_duplicates_and_keeps_record_ids():
    raw = pd.DataFrame({
        "q": ["Q1", "Q1 ", "Q2", "Q3", None],
        "a": ["Answer one", "answer  one", None, "Answer three", "Answer five"],
        "c": ["Cat", "Cat", "Cat", None, "Cat"],
        "u": ["http://x", "http://x", "", "", ""],
    })
    clean, report = clean_dataset(raw, SCHEMA)
    assert report.rows_missing_content == 1      # Q2 has no answer
    assert report.rows_duplicate == 1            # row 1 repeats row 0 apart from case/spaces
    assert clean["record_id"].tolist() == [0, 3, 4]
    assert clean.loc[clean.record_id == 3, "category"].item() == "Uncategorized"


def test_clean_dataset_reports_missing_columns():
    with pytest.raises(ValueError, match="missing required column"):
        clean_dataset(pd.DataFrame({"q": ["x"]}), SCHEMA)


@pytest.mark.parametrize("raw", [
    b"Name,Skills\nAsha,\"Python, SQL\"\n",
    b"\xef\xbb\xbfName,Skills\nAsha,\"Python, SQL\"\n",   # UTF-8 byte-order mark (Excel)
    b"Name;Skills\nAsha;Python, SQL\n",                     # semicolon-delimited export
    b"Name\tSkills\nAsha\tPython, SQL\n",
    "Name\tSkills\nAsha\tPython, SQL\n".encode("utf-16"),   # Excel "Unicode Text"
])
def test_read_csv_handles_common_spreadsheet_exports(raw):
    df = read_csv(io.BytesIO(raw))
    assert list(df.columns) == ["Name", "Skills"]
    assert df.iloc[0].tolist() == ["Asha", "Python, SQL"]


@pytest.mark.parametrize("raw", [b"  \n", b"PK\x03\x04 excel bytes", b"Name\x00,x\n"])
def test_read_csv_rejects_empty_and_non_text_files(raw):
    with pytest.raises(ValueError):
        read_csv(io.BytesIO(raw))


def test_read_csv_keeps_columns_when_a_row_has_an_extra_field():
    df = read_csv(io.BytesIO(b"Name,Skills\nAsha,Python,extra\nRavi,Java\n"))
    assert list(df.columns) == ["Name", "Skills"] and df["Name"].tolist() == ["Asha", "Ravi"]


def test_suggest_schema_makes_every_field_searchable():
    raw = pd.DataFrame({"Name": ["Asha"], "Email": ["a@example.com"], "Skills": ["Python"],
                        "Profile URL": ["https://example.com"], "html": ["<div><p>x</p></div>"],
                        "Unnamed: 0": ["0"]})
    schema = suggest_schema(raw)
    assert schema.title_column == "Name"
    assert schema.content_columns == ("Email", "Skills")
    records, _ = clean_dataset(raw, schema)
    assert records.loc[0, "content"] == "Email: a@example.com\nSkills: Python"


def test_suggest_schema_for_question_answer_and_single_column_files():
    qa = suggest_schema(pd.DataFrame({"question": ["q"], "answer": ["a"]}))
    assert (qa.title_column, qa.content_columns) == ("question", ("answer",))
    single = suggest_schema(pd.DataFrame({"Name": ["Asha"]}))
    assert (single.title_column, single.content_columns) == (None, ("Name",))


def test_builtin_dataset_is_cleaned_as_documented():
    clean, report = load_builtin_dataset(save_processed=False)
    assert report.rows_loaded == 156 and report.rows_kept == 156
    assert report.categories_normalized == 20
    assert "Scholarship, Cost & AID" not in set(clean["category"])
    assert not clean["content"].str.contains("\r").any()


# --- Stage 2: documents ----------------------------------------------------------------------
def test_short_text_is_one_window_and_long_text_is_split_with_overlap():
    assert split_into_windows("One. Two.", 10, 3) == ["One. Two."]
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    windows = split_into_windows(text, max_words=50, overlap_words=10)
    assert len(windows) > 1
    assert all(len(w.split()) <= 50 for w in windows)
    assert windows[0].split(".")[-2].strip() in windows[1]     # overlap carries the last sentence


def test_chunks_keep_header_and_record_link():
    clean, _ = load_builtin_dataset(save_processed=False)
    chunks = build_chunks(clean, UTD_FAQ_SCHEMA)
    assert {c.record_id for c in chunks} == set(clean["record_id"])
    long_parts = [c for c in chunks if c.parts > 1]
    assert long_parts, "the dataset has long answers that must be split"
    for c in long_parts:
        assert c.text.startswith("Category:") and f"Question: {c.title}" in c.text
    assert max(len(c.text.split()) for c in chunks) < 256


# --- Stage 4: vector store --------------------------------------------------------------------
def test_faiss_store_returns_cosine_ranked_results_and_round_trips(tmp_path):
    clean, _ = load_builtin_dataset(save_processed=False)
    chunks = build_chunks(clean.head(3), UTD_FAQ_SCHEMA)
    vectors = np.eye(len(chunks), 8, dtype="float32")
    store = FaissVectorStore.build(vectors, chunks, {"fingerprint": "abc"})
    hits = store.search(vectors[[1]], top_k=2)
    assert hits[0].chunk.chunk_id == 1 and hits[0].score == pytest.approx(1.0)
    store.save(tmp_path)
    loaded = FaissVectorStore.load(tmp_path)
    assert loaded.chunks == chunks and FaissVectorStore.stored_fingerprint(tmp_path) == "abc"


# --- Stages 6-7: grounding -------------------------------------------------------------------
def test_prompt_contains_required_instruction_verbatim():
    required = ("Answer using only the retrieved context. If the context does not contain the answer, "
                "say: \"I could not find this information in the provided dataset.\" Do not invent facts.")
    assert GROUNDING_INSTRUCTION == required
    assert required in SYSTEM_PROMPT


@pytest.mark.parametrize("text,expected", [
    ("I could not find this information in the provided dataset.", True),
    ('"I could not find this information in the provided dataset"', True),
    ("The code is 009741 [S1].", False),
    ("The code is 009741. I could not find this information in the provided dataset.", False),
])
def test_is_not_found(text, expected):
    assert is_not_found(text) is expected


def test_extract_citations_in_order_without_duplicates():
    assert extract_citations("A [S2]. B [S1][S2]. C [S10].") == [2, 1, 10]


def test_answer_normalization():
    assert normalize_answer("Code 009741【S1】 and【S2†L1-L3】.") == "Code 009741[S1] and[S2]."
    assert normalize_answer("up to\u202f20\u202fminutes, non\u2011degree") == "up to 20 minutes, non-degree"
    # Loose variants seen from gpt-oss: spaces, zero-width space, several tags in one bracket.
    assert normalize_answer("A [ S1 ][ S2 ]. B [\u200bS3]. C [S1, S4].") == "A [S1][S2]. B [S3]. C [S1][S4]."
    assert normalize_answer("Ravi (S1) and Vikram (S2, S3).") == "Ravi [S1] and Vikram [S2][S3]."
    assert normalize_answer("See [1] and [Step 2] (Section 3).") == "See [1] and [Step 2] (Section 3)."


class StubLLM:
    """Records the prompt and returns a fixed reply."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def generate(self, system_prompt, user_message, model):
        self.calls.append((system_prompt, user_message))
        return LLMResponse(self.reply, model, 0, 0, 0.0)


@pytest.fixture(scope="module")
def pipeline():
    clean, _ = load_builtin_dataset(save_processed=False)
    return RAGPipeline.from_records(clean, UTD_FAQ_SCHEMA, "test")


def test_unrelated_question_is_refused_before_the_llm(pipeline):
    llm = StubLLM("should not be used")
    result = pipeline.answer("What is the capital of France?", llm)
    assert result.answer == config.NOT_FOUND_MESSAGE
    assert (result.status, result.refusal_stage) == ("not_found", "retrieval")
    assert llm.calls == []


def test_answer_citations_map_to_retrieved_records(pipeline):
    llm = StubLLM("The school code is 009741 [S1].")
    result = pipeline.answer("What is the FAFSA school code?", llm)
    system_prompt, user_message = llm.calls[0]
    assert "[S1]" in user_message and "Question: What is the FAFSA school code?" in user_message
    assert result.status == "answered" and not result.uncited
    assert result.cited_chunks[0].chunk.record_id == 136


def test_llm_refusal_is_normalized(pipeline):
    llm = StubLLM("I could not find this information in the provided dataset")
    result = pipeline.answer("How much is a parking permit?", llm)
    assert result.answer == config.NOT_FOUND_MESSAGE
    assert result.refusal_stage == "llm"


def test_uncited_answer_is_flagged(pipeline):
    result = pipeline.answer("Where is the Parking Office?", StubLLM("It is somewhere on campus."))
    assert result.status == "answered" and result.uncited


# --- Uploaded datasets: column guessing, hybrid retrieval, whole-dataset context -------------
CANDIDATES = pd.DataFrame({
    "Name": ["Asha Verma", "Ravi Kumar", "Meena Iyer", "Vikram Singh"],
    "Skills": ["Python, SQL, Power BI", "Java, Spring Boot, Docker", "PyTorch, NLP, FAISS", "Kubernetes, Docker"],
    "Education": ["B.Tech Computer Science", "B.E. Information Technology", "M.Sc Data Science", "B.Tech Mechanical"],
    "Experience (years)": ["2", "3", "1", "6"],
})


@pytest.fixture(scope="module")
def upload_pipeline():
    schema = suggest_schema(CANDIDATES)
    records, _ = clean_dataset(CANDIDATES, schema)
    return RAGPipeline.from_records(records, schema, "candidates.csv", hybrid=True)


def test_key_value_csv_uses_first_column_as_label():
    raw = pd.DataFrame({"Section": ["Name", "Skills", "Internship"],
                        "Details": ["Kiran Rao", "Python, PyTorch", "ML Intern at Fabrikam Labs"]})
    schema = suggest_schema(raw)
    assert (schema.title_column, schema.content_columns) == ("Section", ("Details",))
    chunk = build_chunks(clean_dataset(raw, schema)[0], schema)[2]
    assert chunk.text == "Section: Internship\nDetails: ML Intern at Fabrikam Labs"


def test_multi_column_rows_are_chunked_without_an_extra_label(upload_pipeline):
    assert upload_pipeline.store.chunks[0].text == (
        "Name: Asha Verma\nSkills: Python, SQL, Power BI\nEducation: B.Tech Computer Science\n"
        "Experience (years): 2"
    )


def test_keyword_index_ignores_stopwords_and_common_terms():
    index = KeywordIndex(["Skills: Docker", "Skills: Python", "Skills: Java"])
    scores = index.scores("Who knows Docker skills?")
    assert scores[0] > 0 and scores[1] == scores[2] == 0   # "skills" is in every chunk: not distinctive


def test_hybrid_retrieval_finds_exact_keyword_matches(upload_pipeline):
    hits = upload_pipeline.retrieve("Which candidate studied data science?", top_k=1)
    assert hits[0].chunk.title == "Meena Iyer" and hits[0].keyword_score > 0
    docker = {h.chunk.title for h in upload_pipeline.retrieve("Who knows Docker?", top_k=2)}
    assert docker == {"Ravi Kumar", "Vikram Singh"}


def test_small_dataset_is_sent_whole(upload_pipeline):
    llm = StubLLM("Vikram Singh has the most experience, 6 years [S1].")
    result = upload_pipeline.answer("Who has the most experience?", llm, top_k=2, min_similarity=0.9,
                                    whole_dataset_max_words=2000)
    assert result.whole_dataset and len(result.retrieved) == 4 and all(r.sent_to_llm for r in result.retrieved)
    assert "every record of the dataset (4 records)" in llm.calls[0][1]


def test_partial_context_is_flagged_to_the_llm(upload_pipeline):
    llm = StubLLM("Ravi Kumar [S1].")
    result = upload_pipeline.answer("Who knows Docker?", llm, top_k=2, whole_dataset_max_words=0)
    assert not result.whole_dataset and len(result.retrieved) == 2
    assert "NOT the whole dataset" in llm.calls[0][1]


def test_rate_limit_message_is_readable_and_hides_account_details():
    raw = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in "
           "organization `org_123` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 198951, "
           "Requested 1910. Please try again in 6m11.952s.'}}")
    msg = rate_limit_message(raw, "openai/gpt-oss-120b")
    assert "daily token limit" in msg and "about 6 minutes" in msg and "another model" in msg
    assert "org_" not in msg


def test_rate_limit_is_reported_as_such(pipeline):
    from rag.llm import LLMRateLimitError

    class LimitedLLM:
        def generate(self, system_prompt, user_message, model):
            raise LLMRateLimitError("limit reached")

    result = pipeline.answer("Where is the Parking Office?", LimitedLLM())
    assert result.status == "error" and result.rate_limited
