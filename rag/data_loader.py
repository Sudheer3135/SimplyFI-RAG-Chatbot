"""Stage 1 - Load the dataset and clean missing or duplicate records.

The loader works on a `DatasetSchema` that names which columns hold the
searchable text. The same code therefore cleans both the built-in UT Dallas
FAQ dataset and any CSV a user uploads in the UI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rag import config


@dataclass(frozen=True)
class DatasetSchema:
    """Describes which source columns play which role."""

    content_columns: tuple[str, ...]          # main searchable text (required)
    title_column: str | None = None           # e.g. the FAQ question
    category_column: str | None = None
    source_column: str | None = None          # e.g. a URL for citations
    title_label: str = "Title"                # labels used in document text
    content_label: str = "Content"
    category_aliases: dict[str, str] = field(default_factory=dict)

    def required_columns(self) -> list[str]:
        cols = list(self.content_columns)
        for col in (self.title_column, self.category_column, self.source_column):
            if col:
                cols.append(col)
        return cols


# Schema of the built-in dataset (Hugging Face: Rami/FAQ_student_accesiblity_for_UTD).
UTD_FAQ_SCHEMA = DatasetSchema(
    content_columns=("Answering",),
    title_column="Question",
    category_column="Label",
    source_column="URL",
    title_label="Question",
    content_label="Answer",
    category_aliases=config.CATEGORY_ALIASES,
)


@dataclass
class CleaningReport:
    rows_loaded: int = 0
    rows_missing_content: int = 0
    rows_duplicate: int = 0
    categories_normalized: int = 0
    rows_kept: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def normalize_text(value: object) -> str:
    """Normalize line endings and whitespace; return '' for missing values."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_csv(path_or_buffer) -> pd.DataFrame:
    """Read a CSV as text columns. Falls back to Latin-1 for non-UTF-8 files."""
    try:
        return pd.read_csv(path_or_buffer, dtype=str, keep_default_na=True)
    except UnicodeDecodeError:
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        return pd.read_csv(path_or_buffer, dtype=str, keep_default_na=True, encoding="latin-1")


def clean_dataset(raw: pd.DataFrame, schema: DatasetSchema) -> tuple[pd.DataFrame, CleaningReport]:
    """Return a cleaned DataFrame with the standard columns

    record_id, title, content, category, source

    `record_id` is the row's 0-based position in the original file, so every
    search result can be traced back to its source record.
    """
    missing = [c for c in schema.required_columns() if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(missing)}")

    report = CleaningReport(rows_loaded=len(raw))
    df = pd.DataFrame({"record_id": range(len(raw))})

    content_parts = {col: raw[col].map(normalize_text) for col in schema.content_columns}
    if len(schema.content_columns) == 1:
        df["content"] = content_parts[schema.content_columns[0]].to_numpy()
    else:
        # Several text columns: keep each value with its column name.
        df["content"] = [
            "\n".join(f"{col}: {vals[col]}" for col in schema.content_columns if vals[col])
            for vals in pd.DataFrame(content_parts).to_dict("records")
        ]

    def optional(col: str | None) -> pd.Series:
        if col is None:
            return pd.Series([""] * len(raw))
        return raw[col].map(normalize_text).reset_index(drop=True)

    df["title"] = optional(schema.title_column).to_numpy()
    df["category"] = optional(schema.category_column).to_numpy()
    df["source"] = optional(schema.source_column).to_numpy()

    # Missing values: a record without content cannot answer anything -> drop.
    # Missing optional metadata is filled with a neutral value instead.
    has_content = df["content"].str.len() > 0
    report.rows_missing_content = int((~has_content).sum())
    df = df[has_content]
    df.loc[df["category"] == "", "category"] = "Uncategorized"

    if schema.category_aliases:
        aliased = df["category"].isin(schema.category_aliases.keys())
        report.categories_normalized = int(aliased.sum())
        df["category"] = df["category"].replace(schema.category_aliases)

    # Duplicates: same title and content after whitespace/case normalization.
    dedup_key = (df["title"].str.lower() + "\x00" + df["content"].str.lower()).str.replace(
        r"\s+", " ", regex=True
    )
    duplicated = dedup_key.duplicated(keep="first")
    report.rows_duplicate = int(duplicated.sum())
    df = df[~duplicated].reset_index(drop=True)

    report.rows_kept = len(df)
    return df[["record_id", "title", "content", "category", "source"]], report


def load_builtin_dataset(save_processed: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    """Load and clean the built-in UT Dallas FAQ dataset."""
    path = Path(config.RAW_DATASET_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_dataset.py` first."
        )
    clean, report = clean_dataset(read_csv(path), UTD_FAQ_SCHEMA)
    if save_processed:
        config.CLEAN_DATASET_CSV.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(config.CLEAN_DATASET_CSV, index=False)
    return clean, report
