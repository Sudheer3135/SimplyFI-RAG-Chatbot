"""The full RAG pipeline:

User question -> embedding model -> FAISS vector index -> top-k records
-> LLM prompt with context -> grounded answer

Two options are used for uploaded datasets only (the built-in dataset keeps
the evaluated FAISS-only configuration):

* hybrid retrieval: FAISS and BM25 keyword rankings fused with reciprocal rank
  fusion, so exact names, skills and terms are not missed;
* whole-dataset context: when the entire dataset is small enough, every chunk
  is sent to the LLM, so questions about the whole file (a summary, "who has
  the most ...", a complete list) are answered from all of it.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rag import config
from rag.data_loader import DatasetSchema
from rag.documents import Chunk, build_chunks
from rag.embeddings import Embedder
from rag.keyword_index import KeywordIndex
from rag.llm import (
    SYSTEM_PROMPT,
    GroqLLM,
    LLMError,
    LLMRateLimitError,
    build_user_message,
    extract_citations,
    format_context,
    is_not_found,
    normalize_answer,
)
from rag.vector_store import FaissVectorStore, SearchResult


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
    sent_to_llm: bool          # passed the similarity floor and was in the prompt
    keyword_score: float = 0.0 # BM25 score (hybrid retrieval only)
    tag: int | None = None     # [S<tag>] label used in the prompt
    cited: bool = False        # the answer cites this chunk


@dataclass
class RAGAnswer:
    question: str
    answer: str
    status: str                        # "answered" | "not_found" | "error"
    refusal_stage: str | None = None   # "retrieval" | "llm" | None
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    model: str | None = None
    min_similarity: float = config.MIN_SIMILARITY
    latency_s: float = 0.0
    uncited: bool = False              # answered without citing any record
    whole_dataset: bool = False        # every chunk of the dataset was sent to the LLM
    rate_limited: bool = False         # the error was the model's rate limit
    fallback_from: str | None = None   # model that was rate-limited before this answer's model was used
    error: str | None = None

    @property
    def cited_chunks(self) -> list[RetrievedChunk]:
        return [r for r in self.retrieved if r.cited]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "status": self.status,
            "refusal_stage": self.refusal_stage,
            "model": self.model,
            "latency_s": round(self.latency_s, 2),
            "uncited": self.uncited,
            "whole_dataset": self.whole_dataset,
            "error": self.error,
            "retrieved": [
                {
                    "rank": r.rank,
                    "record_id": r.chunk.record_id,
                    "part": f"{r.chunk.part}/{r.chunk.parts}",
                    "score": round(r.score, 4),
                    "keyword_score": round(r.keyword_score, 3),
                    "sent_to_llm": r.sent_to_llm,
                    "tag": f"S{r.tag}" if r.tag else None,
                    "cited": r.cited,
                    "title": r.chunk.title,
                }
                for r in self.retrieved
            ],
        }


def dataset_fingerprint(records: pd.DataFrame, schema: DatasetSchema, embedding_model: str) -> str:
    """Changes whenever the data, schema, chunking or embedding model change,
    so a stale index is never reused for a different dataset."""
    digest = hashlib.sha256()
    digest.update(records.to_csv(index=False).encode())
    digest.update(repr(schema).encode())
    digest.update(f"{embedding_model}|{config.CHUNK_MAX_WORDS}|{config.CHUNK_OVERLAP_WORDS}".encode())
    return digest.hexdigest()[:16]


class RAGPipeline:
    def __init__(self, store: FaissVectorStore, embedder: Embedder, dataset_name: str, hybrid: bool = False):
        self.store = store
        self.embedder = embedder
        self.dataset_name = dataset_name
        self.keywords = KeywordIndex([c.text for c in store.chunks]) if hybrid else None
        self.total_words = sum(len(c.text.split()) for c in store.chunks)

    @property
    def hybrid(self) -> bool:
        return self.keywords is not None

    @property
    def fingerprint(self) -> str:
        return self.store.metadata["fingerprint"]

    @classmethod
    def from_records(
        cls,
        records: pd.DataFrame,
        schema: DatasetSchema,
        dataset_name: str,
        index_dir: Path | None = None,
        embedding_model: str = config.EMBEDDING_MODEL,
        hybrid: bool = False,
    ) -> "RAGPipeline":
        """Build (or load a matching cached) FAISS index for the given records."""
        embedder = Embedder(embedding_model)
        fingerprint = dataset_fingerprint(records, schema, embedding_model)

        if index_dir and FaissVectorStore.stored_fingerprint(index_dir) == fingerprint:
            return cls(FaissVectorStore.load(index_dir), embedder, dataset_name, hybrid)

        chunks = build_chunks(records, schema)
        if not chunks:
            raise ValueError("The dataset produced no searchable text.")
        embeddings = embedder.encode([c.text for c in chunks])
        metadata = {
            "fingerprint": fingerprint,
            "dataset_name": dataset_name,
            "embedding_model": embedding_model,
            "dimension": int(embeddings.shape[1]),
            "records": int(len(records)),
            "chunks": len(chunks),
        }
        store = FaissVectorStore.build(embeddings, chunks, metadata)
        if index_dir:
            store.save(index_dir)
        return cls(store, embedder, dataset_name, hybrid)

    # --- Stage 5: retrieval ----------------------------------------------------
    def retrieve(self, question: str, top_k: int = config.TOP_K) -> list[SearchResult]:
        query = self.embedder.encode_query(question)
        if not self.hybrid:
            return self.store.search(query, top_k)

        # Hybrid: rank every chunk by cosine similarity and by BM25, then fuse
        # the two rankings with reciprocal rank fusion (RRF).
        dense = self.store.search(query, self.store.index.ntotal)
        cosine = {hit.chunk.chunk_id: hit.score for hit in dense}
        keyword = self.keywords.scores(question)
        fused: dict[int, float] = {}
        for hit in dense:
            fused[hit.chunk.chunk_id] = 1 / (config.RRF_K + hit.rank)
        keyword_order = [int(i) for i in np.argsort(-keyword, kind="stable") if keyword[i] > 0]
        for rank, chunk_id in enumerate(keyword_order, start=1):
            fused[chunk_id] += 1 / (config.RRF_K + rank)
        order = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:top_k]
        return [
            SearchResult(self.store.chunks[cid], cosine[cid], rank, float(keyword[cid]))
            for rank, cid in enumerate(order, start=1)
        ]

    # --- Stages 6-7: grounded generation --------------------------------------------
    def answer(
        self,
        question: str,
        llm: GroqLLM,
        model: str = config.DEFAULT_LLM_MODEL,
        top_k: int = config.TOP_K,
        min_similarity: float = config.MIN_SIMILARITY,
        whole_dataset_max_words: int = 0,
    ) -> RAGAnswer:
        """Answer from the top-k chunks, or, if the whole dataset has at most
        `whole_dataset_max_words` words, from every chunk (ranked by relevance)."""
        start = time.perf_counter()
        question = question.strip()
        whole = 0 < self.total_words <= whole_dataset_max_words
        hits = self.retrieve(question, self.store.index.ntotal if whole else top_k)

        retrieved: list[RetrievedChunk] = []
        context_items: list[tuple[int, str, str]] = []
        for hit in hits:
            # A chunk goes to the LLM if it is close in meaning, or (hybrid) shares a
            # distinctive keyword with the question, or the whole dataset is sent.
            sent = whole or hit.score >= min_similarity or hit.keyword_score > 0
            item = RetrievedChunk(hit.chunk, hit.score, hit.rank, sent_to_llm=sent,
                                  keyword_score=hit.keyword_score)
            if item.sent_to_llm:
                item.tag = len(context_items) + 1
                context_items.append((item.tag, _chunk_header(hit.chunk), hit.chunk.text))
            retrieved.append(item)

        result = RAGAnswer(question=question, answer="", status="", retrieved=retrieved, model=model,
                           min_similarity=min_similarity, whole_dataset=whole)

        if not context_items:
            # Nothing in the dataset is even topically close: refuse without
            # giving the LLM a chance to answer from general knowledge.
            result.answer = config.NOT_FOUND_MESSAGE
            result.status, result.refusal_stage = "not_found", "retrieval"
            result.latency_s = time.perf_counter() - start
            return result

        if whole:
            coverage = f"The context contains every record of the dataset ({self.store.metadata['records']} records)."
        else:
            coverage = (f"The context contains only the {len(context_items)} chunk(s) most relevant to the "
                        f"question, out of {self.store.metadata['chunks']} in the dataset.")
        user_message = build_user_message(question, format_context(context_items), coverage, partial=not whole)
        try:
            response = llm.generate(SYSTEM_PROMPT, user_message, model)
        except LLMError as exc:
            result.status, result.error = "error", str(exc)
            result.rate_limited = isinstance(exc, LLMRateLimitError)
            result.answer = f"Sorry, the language model could not be reached: {exc}"
            result.latency_s = time.perf_counter() - start
            return result

        result.model = response.model
        text = normalize_answer(response.text)
        if is_not_found(text):
            result.answer = config.NOT_FOUND_MESSAGE
            result.status, result.refusal_stage = "not_found", "llm"
        else:
            result.answer = text
            result.status = "answered"
            cited_tags = set(extract_citations(text))
            for item in retrieved:
                item.cited = item.tag in cited_tags
            result.uncited = not any(item.cited for item in retrieved)

        result.latency_s = time.perf_counter() - start
        return result


def _chunk_header(chunk: Chunk) -> str:
    parts = [f"record {chunk.record_id}"]
    if chunk.parts > 1:
        parts.append(f"part {chunk.part}/{chunk.parts}")
    if chunk.source:
        parts.append(f"source: {chunk.source}")
    return "(" + ", ".join(parts) + ")"

