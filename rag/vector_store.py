"""Stage 4 - Store embeddings in a FAISS index and search it.

`IndexFlatIP` performs exact inner-product search. Because the vectors are
L2-normalized, the score of each hit is its cosine similarity to the question
(range -1 to 1, higher = more similar). With a few hundred chunks, exact
search takes well under a millisecond, so no approximate index is needed.

Position i in the FAISS index always corresponds to `chunks[i]`, which keeps
search results linked to their original dataset records.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from rag.documents import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float     # cosine similarity
    rank: int        # 1-based
    keyword_score: float = 0.0   # BM25 score (hybrid retrieval only)


class FaissVectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], metadata: dict):
        if index.ntotal != len(chunks):
            raise ValueError("FAISS index size does not match the number of chunks")
        self.index = index
        self.chunks = chunks
        self.metadata = metadata

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: list[Chunk], metadata: dict) -> "FaissVectorStore":
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return cls(index, chunks, metadata)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        top_k = min(top_k, self.index.ntotal)
        scores, positions = self.index.search(query_vector, top_k)
        return [
            SearchResult(chunk=self.chunks[pos], score=float(score), rank=rank)
            for rank, (pos, score) in enumerate(zip(positions[0], scores[0]), start=1)
            if pos != -1
        ]

    # --- persistence ---------------------------------------------------------
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1)
        )
        (directory / "metadata.json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "FaissVectorStore":
        index = faiss.read_index(str(directory / "faiss.index"))
        chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text())]
        metadata = json.loads((directory / "metadata.json").read_text())
        return cls(index, chunks, metadata)

    @staticmethod
    def stored_fingerprint(directory: Path) -> str | None:
        path = directory / "metadata.json"
        if not path.exists():
            return None
        return json.loads(path.read_text()).get("fingerprint")
