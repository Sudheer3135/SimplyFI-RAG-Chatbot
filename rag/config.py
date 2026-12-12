"""Central configuration for the RAG chatbot.

Every tunable value lives here so that each pipeline stage can be explained
and changed in one place.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Dataset -----------------------------------------------------------------
RAW_DATASET_CSV = PROJECT_ROOT / "data" / "raw" / "utd_faq_original.csv"
CLEAN_DATASET_CSV = PROJECT_ROOT / "data" / "processed" / "utd_faq_clean.csv"

# Column names in the source CSV, and the names used inside the project.
SOURCE_COLUMNS = {
    "Question": "question",
    "Answering": "answer",
    "URL": "source_url",
    "Label": "category",
}

# The source uses two spellings for the same financial-aid category.
CATEGORY_ALIASES = {
    "Scholarship, Cost & AID": "Costs, Scholarships & Aid",
}

# --- Document preparation ------------------------------------------------------
# Long answers are split into overlapping word windows so that no chunk is
# truncated by the embedding model (max 512 word pieces for the model below).
CHUNK_MAX_WORDS = 180
CHUNK_OVERLAP_WORDS = 40

# --- Embeddings --------------------------------------------------------------
# Sentence Transformers model trained on question/answer pairs for semantic
# search. 384-dimensional vectors, ~90 MB, runs comfortably on CPU / Apple M2.
EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"

# --- Vector index --------------------------------------------------------------
INDEX_DIR = PROJECT_ROOT / "index"

# --- Retrieval -----------------------------------------------------------------
TOP_K = 4
# Cosine-similarity floor. Chunks scoring below it are not sent to the LLM.
# If no chunk reaches it, the question is clearly unrelated to the dataset and
# the refusal is returned without an LLM call. Calibrated in
# evaluation/calibrate_threshold.py; see README "Grounding".
MIN_SIMILARITY = 0.30
# Default floor for user-uploaded CSVs. Not calibrated (there are no labelled
# questions for an arbitrary upload): it is lower because structured rows such as
# CV records ("Name: ... Skills: ...") score lower than FAQ prose. The grounding
# instruction to the LLM remains the main guard against unsupported answers.
UPLOAD_MIN_SIMILARITY = 0.15
# Uploads: reciprocal-rank-fusion constant for hybrid (FAISS + BM25) retrieval,
# and the size up to which the whole dataset is sent to the LLM (about 2,700 tokens).
RRF_K = 60
UPLOAD_WHOLE_DATASET_MAX_WORDS = 2000

# --- LLM (Groq) ---------------------------------------------------------------
# Open-weight models served by Groq. Availability is checked at runtime against
# the Groq /models endpoint, so a retired model is never offered in the UI.
LLM_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
DEFAULT_LLM_MODEL = LLM_MODELS[0]
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 1024

# --- Grounding ------------------------------------------------------------------
NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."
