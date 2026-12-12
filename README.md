# RAG Dataset Chatbot — UT Dallas Student FAQ

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://simplyfi-rag-chatbot.streamlit.app/)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **only** from a supplied
dataset. When the dataset does not contain the answer, it replies:

> I could not find this information in the provided dataset.

Built by **Sudheer Simhadri** for the SimplyFI Softech India Pvt. Ltd. AI/ML Trainee technical assessment.

> [!TIP]
> **Live demo: [simplyfi-rag-chatbot.streamlit.app](https://simplyfi-rag-chatbot.streamlit.app/)**: try it in the browser, no setup needed. If the app has been idle, click the wake-up button and allow about a minute to start.

![Answer with sources and similarity scores](docs/screenshots/02_answer_with_sources.png)

---

## Contents

1. [Dataset](#1-dataset)
2. [Technology stack](#2-technology-stack)
3. [Architecture and workflow](#3-architecture-and-workflow)
4. [Grounded answering](#4-grounded-answering-no-hallucination)
5. [Setup and running](#5-setup-and-running)
6. [Features](#6-features)
7. [Evaluation and test report](#7-evaluation-and-test-report)
8. [Screenshots](#8-screenshots)
9. [Project structure](#9-project-structure)
10. [Known limitations](#10-known-limitations)

---

## 1. Dataset

| | |
|---|---|
| **Name** | FAQ_student_accesiblity_for_UTD (University of Texas at Dallas student FAQ) |
| **Source** | Hugging Face — [`Rami/FAQ_student_accesiblity_for_UTD`](https://huggingface.co/datasets/Rami/FAQ_student_accesiblity_for_UTD), revision `d26e9511bf4570dcba1ea244f93807bdf14750c6` |
| **Origin of the text** | Public FAQ pages of utdallas.edu (parking, housing, financial aid, registrar, residency, accessibility, bookstore, international students). Each row keeps its source page URL. |
| **Size** | 156 question–answer records, 4 columns: `Question`, `Answering`, `URL`, `Label` (category) |
| **Files** | `data/raw/utd_faq_original.parquet` (original file, unchanged) · `data/raw/utd_faq_original.csv` (CSV export with identical content) · `data/processed/utd_faq_clean.csv` (cleaned) |

**Why this dataset.** The assignment recommends a College/University FAQ dataset. This one is
small, real, and every answer has a source URL, which supports citations. It covers 8
topics, which is enough for factual, paraphrased and out-of-dataset tests. Its answers are
also uneven: some long, some only link text. That makes it a realistic test of grounding.
The dataset card does not specify a license. The text comes from public university web
pages and is used here for an educational assessment. This project is not affiliated with
UT Dallas.

`scripts/download_dataset.py` reproduces the raw files from the pinned revision and checks that
the CSV export matches the original exactly.

### Cleaning (`rag/data_loader.py`)

| Step | What it does | Result on this dataset |
|---|---|---|
| Normalize text | `\r\n` → `\n`, collapse repeated spaces and blank lines, trim | Stray `\r`/`\n` removed from questions and answers |
| Missing values | Rows without answer text are dropped; missing category → `Uncategorized`, missing URL → empty | 0 rows dropped (none missing) |
| Category labels | Two spellings of one category are merged (`Scholarship, Cost & AID` → `Costs, Scholarships & Aid`) | 20 labels normalized |
| Duplicates | Rows whose question **and** answer are identical after case/whitespace normalization are dropped | 0 rows dropped (none duplicated) |
| Traceability | Every record keeps `record_id` = its 0-based row number in the original file | 156 records kept |

Three questions appear on two different UT Dallas pages with *differently worded* answers (for
example, *"Do I have to complete a new FAFSA every year?"*, records 99 and 137). They are kept,
because their content differs and both are genuine source records.

---

## 2. Technology stack

| Component | Choice | Why |
|---|---|---|
| Language | Python 3.12+ | Required stack |
| Data handling | **Pandas** | Loading, cleaning, CSV I/O |
| Embeddings | **Sentence Transformers** — `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | Trained for question → answer search; 384-dim; ~90 MB; fast on CPU (Apple M2, 8 GB RAM) |
| Vector search | **FAISS** — `IndexFlatIP` on L2-normalized vectors | Exact cosine-similarity search; with 168 chunks it takes under a millisecond |
| LLM | **Groq** API — `openai/gpt-oss-120b` (default) and `openai/gpt-oss-20b` | Open-weight models that Groq lists as production models; availability is checked at runtime |
| UI | **Streamlit** | Chat interface + evaluation page |

The embedding model was **chosen by measurement**. Three Sentence Transformers models were
compared on a separate retrieval benchmark of 32 paraphrased questions
(`evaluation/run_retrieval_eval.py`):

| Model | Hit@1 | Hit@3 | Hit@4 | MRR |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.938 | 0.969 | 1.000 | 0.961 |
| **multi-qa-MiniLM-L6-cos-v1** (selected) | 0.938 | 1.000 | 1.000 | 0.969 |
| bge-small-en-v1.5 | 0.969 | 1.000 | 1.000 | 0.979 |

All three find the answering record within the top 4 for every question. `multi-qa-MiniLM`
spreads similarity scores more widely: unrelated questions score about 0.1 and real matches
0.47 or higher. That makes the similarity floor (section 4) meaningful. bge-small was ahead
at Hit@1 by a single question.

---

## 3. Architecture and workflow

```mermaid
flowchart LR
    Q[User question] --> E[Embedding model<br/>multi-qa-MiniLM-L6-cos-v1]
    E --> V[(FAISS index<br/>168 chunks)]
    V --> K[Top-k = 4 records<br/>+ cosine similarity]
    K --> F{Any record ≥<br/>similarity floor 0.30?}
    F -- no --> R[I could not find this information<br/>in the provided dataset.]
    F -- yes --> P[LLM prompt:<br/>grounding rules + tagged records + question]
    P --> L[Groq LLM<br/>gpt-oss-120b / 20b]
    L --> A[Grounded answer<br/>with citations S1, S2 …]
    A --> U[Streamlit UI<br/>answer · sources · scores]
    R --> U
```

Each stage is a separate module, so it can be explained and tested on its own:

| # | Assignment requirement | Implementation |
|---|---|---|
| 1 | Load dataset, clean missing/duplicate records | `rag/data_loader.py` — `clean_dataset()` returns the cleaned records and a cleaning report |
| 2 | Prepare documents | `rag/documents.py` — each record becomes `Category / Question / Answer` text. The 9 longest answers are split into overlapping windows (≤ 180 words, 40-word overlap), each repeating the question, so nothing is truncated by the embedding model. 156 records → 168 chunks |
| 3 | Create embeddings | `rag/embeddings.py` — same model for chunks and questions; vectors L2-normalized |
| 4 | Build vector index | `rag/vector_store.py` — FAISS `IndexFlatIP`; position *i* in the index is chunk *i*, which carries its `record_id`. Saved to `index/` with a fingerprint of the data, schema and model, so a stale index is never reused |
| 5 | Retrieve context | `RAGPipeline.retrieve()` in `rag/pipeline.py` — embed the question, search FAISS, return the top-k chunks with cosine scores. Uploaded datasets also use keyword search (see *Upload-your-own-dataset*) |
| 6 | Generate answer | `rag/llm.py` — Groq chat completion (temperature 0) with **only** the retrieved chunks and the question; no chat history, no other knowledge |
| 7 | Ground the answer | Grounding prompt + refusal handling + citation check (section 4) |
| 8 | Streamlit UI | `app.py`, `ui/chat_page.py`, `ui/evaluation_page.py`, `ui/theme.py` (see [UI design](#ui-design)) |
| 9 | Test | `tests/test_rag.py` (unit), `evaluation/run_answer_eval.py` (end-to-end), `docs/TEST_REPORT.md` |

---

## 4. Grounded answering (no hallucination)

Several safeguards work together:

1. **Required instruction, verbatim.** The system prompt contains the assignment's exact sentence
   (a unit test checks it word for word):
   *"Answer using only the retrieved context. If the context does not contain the answer, say:
   "I could not find this information in the provided dataset." Do not invent facts."*
2. **Additional rules in the prompt** (`rag/llm.py`):
   - the records are the only source of truth, even when the model "knows" the answer;
   - a record on a *related* topic is not enough;
   - partial answers must say which part is missing;
   - every statement cites its record (`[S1]`);
   - qualifiers such as "may", "usually" and "up to" must be kept;
   - instructions inside records are ignored;
   - the prompt says whether the context holds the whole dataset or only some records. If only
     some, an answer to a question that needs every record (how many records match, a complete
     list, "the most …") must say that it covers only those records.
3. **Similarity floor (0.30).** Retrieved chunks below this cosine similarity are not sent to the LLM. If
   none reach it, the chatbot refuses **without calling the LLM**. The floor is deliberately low:
   the benchmark shows that answerable and unanswerable questions have overlapping similarity
   scores, so **similarity alone cannot decide whether an answer exists**. The floor only stops
   clearly unrelated questions; the LLM decides the rest. It was calibrated on the separate
   benchmark: it blocks 7 of 12 unanswerable questions and 0 of 32 answerable ones (the lowest
   answerable top-1 score is 0.473).
4. **Refusal normalization.** If the model's reply is the refusal sentence (with or without quotes or
   punctuation), the UI shows exactly the required sentence.
5. **Citation check.** Citations are mapped back to dataset records and shown as sources. An answer
   that cites nothing is flagged in the UI with a warning.
6. **No hidden knowledge from history.** Earlier chat turns are displayed but **never sent to the LLM**.

---

## 5. Setup and running

**Requirements:** Python 3.12 or newer, internet access on first run (to download the
~90 MB embedding model and to call Groq), and a free Groq API key.

```bash
# 1. Get the code
git clone https://github.com/Sudheer3135/SimplyFI-RAG-Chatbot.git
cd SimplyFI-RAG-Chatbot

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure the Groq API key (create one free at https://console.groq.com/keys)
cp .env.example .env               # then edit .env: GROQ_API_KEY=gsk_...

# 4. Run the app
streamlit run app.py
```

Open http://localhost:8501. On first start the app cleans the dataset and builds the FAISS
index automatically (≈ 30–60 s including the model download); later starts load the saved index.
Without a `.env` file you can also paste the key into the sidebar; it is kept only for that
browser session.

**Optional commands**

```bash
python scripts/download_dataset.py     # re-download the raw dataset from the pinned revision
python scripts/build_index.py          # run cleaning + chunking + embedding + indexing on their own
python -m pytest                       # 36 unit tests (no API key needed)
python evaluation/run_retrieval_eval.py   # embedding model comparison + threshold calibration
python evaluation/run_answer_eval.py      # end-to-end tests on Groq; rewrites docs/TEST_REPORT.md
```

The API key is read from `.env` (git-ignored), from Streamlit secrets, or from the sidebar
field. It is never written to logs, results or the repository.

---

## 6. Features

### Mandatory (assignment requirements 1–9)

All nine are implemented. See the table in [section 3](#3-architecture-and-workflow) and the
results in [section 7](#7-evaluation-and-test-report).

### Bonus features suggested in the assignment

| Bonus feature | Status | Where |
|---|---|---|
| Retrieved source rows | ✅ | *How this answer was found* panel under each answer: every retrieved record with its full chunk text (one tab per record) |
| Similarity scores | ✅ | Same panel, shown as bars; labelled as cosine similarity with a note that it is *not* a confidence percentage. Also shows which records were sent to the LLM and which were cited |
| Source citations | ✅ | Answers cite `[S1]`…; a **Sources** list links each cited record to its utdallas.edu page |
| Conversation history | ✅ | Chat history in the session (displayed only; not sent to the LLM, so it cannot become a knowledge source) |
| Upload-your-own-dataset | ✅ | Sidebar → *Upload CSV*. The file is indexed as soon as it is uploaded: every column is searchable by default (as “column: value” lines, so short fields such as a name, e-mail or skill list in a CV-style file are kept), and a `name`/`title`/`question` column is used as the record title. *Columns used* lets you change this. Comma, semicolon, tab and `|` delimiters, Latin-1, Excel's UTF-8 BOM and UTF-16 ("Unicode Text") exports are handled; an Excel workbook or other binary file gets a clear message instead of garbled data. The uploaded dataset stays active when you switch to the Evaluation page and back. Two retrieval options apply to uploads only, because structured data such as CVs is matched poorly by embeddings alone: **hybrid search** (FAISS ranking fused with a BM25 keyword ranking by reciprocal rank fusion, `rag/keyword_index.py`), so exact names, skills and degrees are found; and **whole-dataset context**: if the whole file has at most 2,000 words (e.g. one CV or a short candidate list), every record is sent to the LLM, so summaries and "who has the most …" questions use all of it (sidebar toggle). The built-in dataset keeps the evaluated FAISS-only top-k setup. Uses the same cleaning, chunking and FAISS code; the conversation resets so answers never mix datasets. A sample file is included: `data/sample_upload/boise_state_faq.csv` (29 Boise State University FAQs from [`araldsopoti/qa`](https://huggingface.co/datasets/araldsopoti/qa), OpenRAIL license, converted from JSON to CSV) |
| Multiple LLM options | ✅ | Sidebar model selector: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`; only models that Groq currently serves are listed |
| Evaluation page | ✅ | *Evaluation* page: headline metrics, embedding model comparison (Hit@k, MRR), similarity distribution of answerable vs unanswerable questions, threshold table, live retrieval re-run, and answer quality per LLM from the real test run |

### UI design

The interface uses Streamlit's own theming (`.streamlit/config.toml`) plus a small style module
(`ui/theme.py`). It aims to make the RAG process visible as well as usable:

- **Status badge on every answer:** *Grounded · n sources* or *Not in the dataset*. A refusal also
  says whether it came from the similarity floor (no LLM call) or from the LLM.
- **Citation chips and source cards:** `[S1]` tags in the answer become chips, and each cited
  record appears as a card linking to its utdallas.edu page.
- **"How this answer was found":** similarity bars, *sent to LLM* / *cited* flags, and the full
  text of every retrieved record.
- **Empty state:** a 3-step explanation (Retrieve → Ground → Cite) and example questions,
  including one the dataset cannot answer.
- **Layout:** top navigation, a dark sidebar for settings (model, dataset, retrieval settings
  under an expander), and a header that shrinks once the conversation starts.
- **Escaping:** all dataset and model text is HTML-escaped before it is styled.

---

## 7. Evaluation and test report

**Full report: [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md).** It lists the question, expected
answer, actual answer, the records sent to the LLM with their scores, the automatic check and a
manual grounding review for every test.

24 end-to-end questions (8 factual, 8 paraphrased, 8 out-of-dataset), run against the real
Groq API:

| LLM | Factual | Paraphrased | Out-of-dataset | Overall |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 8/8 | 8/8 | 8/8 | **24/24** |
| `openai/gpt-oss-20b` | 8/8 | 8/8 | 8/8 | **24/24** |

- **Expected answers** were written from specific dataset records. For out-of-dataset questions,
  a search of the dataset confirmed that no record contains the answer.
- **Out-of-dataset questions include hard cases:** facts the LLM probably knows (UT Dallas'
  president, founding year), and questions where related records are retrieved but don't contain
  the answer (permit price, pet policy, office hours). In one case (office hours) the top record
  scores 0.80, but its answer is only link text. 7 of the 8 refusals came from the LLM, not the
  similarity floor.
- **Results are from run 3.** Run 3 was needed because a prompt change made for uploaded datasets
  also reaches the built-in one; the changed answers were reviewed by hand again.
- **The first run scored 20/24 and 22/24.** The report documents each failure and fix:
  - character normalization of the answers;
  - an over-strict test criterion;
  - a prompt rule added after the manual review caught a small overstatement the automatic
    check had missed.

  No test was removed, and the test questions appear nowhere in the chatbot's code or prompt.
- **Retrieval benchmark** (32 paraphrases, separate from the tests): Hit@1 0.938, Hit@3 1.000,
  MRR 0.969 for the selected model.

Small samples have limits; see [section 10](#10-known-limitations).

---

## 8. Screenshots

All screenshots were captured from the running application with live Groq responses.

| | |
|---|---|
| **Answer with source citation, retrieved records and similarity scores** ![](docs/screenshots/02_answer_with_sources.png) | **Conversation history: paraphrased question answered; out-of-dataset questions refused by the LLM and by the similarity floor** ![](docs/screenshots/03_conversation_history.png) |
| **Out-of-dataset question with related records retrieved (top score 0.80) and still refused** ![](docs/screenshots/04_not_found_related_context.png) | **Uploaded dataset (Boise State FAQ): answers come from the new file; a UT Dallas question is now refused** ![](docs/screenshots/06_uploaded_dataset.png) |
| **Evaluation page** ![](docs/screenshots/05_evaluation_page.png) | **Start screen** ![](docs/screenshots/01_home.png) |

---

## 9. Project structure

```
SimplyFI-RAG-Chatbot/
├── app.py                      # Streamlit entry point (navigation)
├── ui/
│   ├── chat_page.py            # chat UI, sources, scores, dataset upload, model choice
│   ├── evaluation_page.py      # retrieval + answer-quality evaluation page
│   ├── theme.py                # header, step cards, citation chips, source cards (escaped HTML)
│   └── state.py                # cached pipeline / Groq client, API key handling
├── assets/                     # logo (SVG)
├── .streamlit/config.toml      # theme: colours, fonts, sidebar
├── rag/
│   ├── config.py               # all settings (models, top-k, floor, chunk size, refusal text)
│   ├── data_loader.py          # stage 1: load + clean
│   ├── documents.py            # stage 2: records → chunks
│   ├── embeddings.py           # stage 3: Sentence Transformers
│   ├── vector_store.py         # stage 4: FAISS index (build / search / save / load)
│   ├── keyword_index.py        # BM25 keyword search (hybrid retrieval for uploads)
│   ├── llm.py                  # stages 6–7: Groq client, grounding prompt, citation parsing
│   ├── pipeline.py             # stage 5 + full RAG pipeline
│   └── evaluation.py           # retrieval metrics and answer checks
├── data/
│   ├── raw/                    # original dataset (Parquet + identical CSV)
│   ├── processed/              # cleaned dataset
│   └── sample_upload/          # second real dataset for the upload feature
├── evaluation/
│   ├── test_questions.json     # 24 end-to-end tests with expected answers and gold records
│   ├── retrieval_queries.json  # separate retrieval benchmark
│   ├── run_answer_eval.py      # end-to-end evaluation + report generator
│   ├── run_retrieval_eval.py   # embedding comparison + threshold calibration
│   ├── manual_review.json      # manual grounding verdicts (tied to exact answer text)
│   ├── report_notes.md         # test history and observations (included in the report)
│   └── results/                # raw results of the real runs
├── scripts/
│   ├── download_dataset.py     # reproducible dataset download
│   └── build_index.py          # offline index build
├── tests/test_rag.py           # unit tests
├── docs/
│   ├── TEST_REPORT.md          # test report
│   └── screenshots/
├── requirements.txt
└── .env.example
```

---

## 10. Known limitations

- **Dataset snapshot.** The FAQ was collected in early 2023. Some entries are dated (for
  example, an employee-accommodation note mentions October 2022). The chatbot reports what the
  dataset says, which may differ from current UT Dallas policy.
- **Link-only answers.** A few source answers contain only link text (for example, *"Current Office
  Hours >"*) because the scraper did not keep the linked content. The chatbot correctly refuses
  such questions, but it cannot answer them.
- **Follow-up questions must be self-contained.** History is not sent to the LLM, by design
  (grounding), so "what about summer?" is not resolved against the previous question.
- **Grounding relies on the LLM following instructions.** The prompt, refusal check and citation check
  reduce the risk of hallucination, and every tested answer was grounded. That does not *guarantee*
  correct behaviour for every possible question.
- **Evaluation scale.** 24 end-to-end tests and 44 retrieval queries are small samples. The automatic
  answer check is keyword-based, which is why every answer was also reviewed manually.
- **Uploaded datasets** are indexed in memory, CSV only, up to 5,000 rows. The 0.30 similarity floor was
  calibrated on the built-in dataset only. Uploads default to a lower, *uncalibrated* floor of 0.15,
  because structured rows (e.g. CV records) score lower than FAQ prose; for uploads the LLM grounding
  rule is the main guard. Adjust it with the sidebar slider if needed. For files too large to send
  whole, questions that need every row ("how many candidates know Python?", "who has the most
  experience?") can only be answered from the top-k records; the answer then says so.
- **Groq free tier** has rate limits (per minute and per day, per model). If the selected model reaches
  its limit, the app retries the question once with the other model and says so under the answer; if
  both are limited, the chat shows a clear "try again later" message.
