"""Clean the built-in dataset, embed it and save the FAISS index to ./index.

The Streamlit app does this automatically on first start; this script lets
you run the offline stages on their own and see what they produce.

Usage:
    python scripts/build_index.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import config  # noqa: E402
from rag.data_loader import UTD_FAQ_SCHEMA, load_builtin_dataset  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def main() -> None:
    start = time.perf_counter()
    records, report = load_builtin_dataset()
    print("Cleaning report:", report.as_dict())
    print(f"Cleaned dataset written to {config.CLEAN_DATASET_CSV}")

    pipeline = RAGPipeline.from_records(
        records, UTD_FAQ_SCHEMA, "UT Dallas Student FAQ", index_dir=config.INDEX_DIR
    )
    meta = pipeline.store.metadata
    print(
        f"FAISS index: {meta['chunks']} chunks from {meta['records']} records, "
        f"{meta['dimension']}-dim vectors ({meta['embedding_model']})"
    )
    print(f"Saved to {config.INDEX_DIR} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
