"""The full RAG pipeline:

User question -> embedding model -> FAISS vector index -> top-k records
-> LLM prompt with context -> grounded answer
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rag import config
from rag.data_loader import DatasetSchema
from rag.documents import Chunk, build_chunks
from rag.embeddings import Embedder
from rag.llm import (
    SYSTEM_PROMPT,
    GroqLLM,
    LLMError,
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
            "error": self.error,
            "retrieved": [
                {
                    "rank": r.rank,
                    "record_id": r.chunk.record_id,
                    "part": f"{r.chunk.part}/{r.chunk.parts}",
                    "score": round(r.score, 4),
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
    def __init__(self, store: FaissVectorStore, embedder: Embedder, dataset_name: str):
        self.store = store
        self.embedder = embedder
        self.dataset_name = dataset_name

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
    ) -> "RAGPipeline":
        """Build (or load a matching cached) FAISS index for the given records."""
        embedder = Embedder(embedding_model)
        fingerprint = dataset_fingerprint(records, schema, embedding_model)

        if index_dir and FaissVectorStore.stored_fingerprint(index_dir) == fingerprint:
            return cls(FaissVectorStore.load(index_dir), embedder, dataset_name)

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
        return cls(store, embedder, dataset_name)

    # --- Stage 5: retrieval ----------------------------------------------------
    def retrieve(self, question: str, top_k: int = config.TOP_K) -> list[SearchResult]:
        return self.store.search(self.embedder.encode_query(question), top_k)

    # --- Stages 6-7: grounded generation --------------------------------------------
    def answer(
        self,
        question: str,
        llm: GroqLLM,
        model: str = config.DEFAULT_LLM_MODEL,
        top_k: int = config.TOP_K,
        min_similarity: float = config.MIN_SIMILARITY,
    ) -> RAGAnswer:
        start = time.perf_counter()
        question = question.strip()
        hits = self.retrieve(question, top_k)

        retrieved: list[RetrievedChunk] = []
        context_items: list[tuple[int, str, str]] = []
        for hit in hits:
            item = RetrievedChunk(hit.chunk, hit.score, hit.rank, sent_to_llm=hit.score >= min_similarity)
            if item.sent_to_llm:
                item.tag = len(context_items) + 1
                context_items.append((item.tag, _chunk_header(hit.chunk), hit.chunk.text))
            retrieved.append(item)

        result = RAGAnswer(question=question, answer="", status="", retrieved=retrieved, model=model,
                           min_similarity=min_similarity)

        if not context_items:
            # Nothing in the dataset is even topically close: refuse without
            # giving the LLM a chance to answer from general knowledge.
            result.answer = config.NOT_FOUND_MESSAGE
            result.status, result.refusal_stage = "not_found", "retrieval"
            result.latency_s = time.perf_counter() - start
            return result

        user_message = build_user_message(question, format_context(context_items))
        try:
            response = llm.generate(SYSTEM_PROMPT, user_message, model)
        except LLMError as exc:
            result.status, result.error = "error", str(exc)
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

