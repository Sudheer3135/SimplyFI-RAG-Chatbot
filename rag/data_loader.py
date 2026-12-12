"""Stage 1 - Load the dataset and clean missing or duplicate records.

The loader works on a `DatasetSchema` that names which columns hold the
searchable text. The same code therefore cleans both the built-in UT Dallas
FAQ dataset and any CSV a user uploads in the UI.
"""

from __future__ import annotations

import io
import re
import warnings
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
    """Read a CSV as text columns.

    Handles what spreadsheet exports commonly produce: a UTF-8 byte-order
    mark, Latin-1 encoding, and ';', tab or '|' delimiters.
    """
    if hasattr(path_or_buffer, "read"):
        if hasattr(path_or_buffer, "seek"):
            path_or_buffer.seek(0)
        data = path_or_buffer.read()
    else:
        data = Path(path_or_buffer).read_bytes()
    if isinstance(data, bytes):
        data = _decode(data)
    if not data.strip():
        raise ValueError("The file is empty.")
    if "\x00" in data:
        raise ValueError("This is not a text CSV file.")

    # index_col=False: a row with an extra field must not silently turn the
    # first column into the index.
    options = dict(dtype=str, keep_default_na=True, index_col=False)
    with warnings.catch_warnings():
        # Expected while trying "," on a file that uses another delimiter.
        warnings.simplefilter("ignore", pd.errors.ParserWarning)
        df = pd.read_csv(io.StringIO(data), **options)
        if df.shape[1] == 1:
            header = data.lstrip().splitlines()[0]
            for sep in (";", "\t", "|"):
                if sep in header:
                    df = pd.read_csv(io.StringIO(data), sep=sep, **options)
                    break
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _decode(data: bytes) -> str:
    if data.startswith(b"PK\x03\x04"):
        raise ValueError("This looks like an Excel workbook (.xlsx). In Excel, use "
                         "File → Save As → CSV, then upload the CSV file.")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 (Excel "Unicode Text")
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


_TITLE_NAMES = ("question", "title", "name", "full name", "candidate name", "candidate", "subject", "heading")
_CATEGORY_NAMES = ("category", "label", "topic", "type", "department")
_SOURCE_NAMES = ("url", "link", "source", "website", "href")
_HTML = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")


def _match_column(columns: list[str], names: tuple[str, ...]) -> str | None:
    lowered = {c: c.lower().replace("_", " ").strip() for c in columns}
    for name in names:  # exact names first, in order of preference
        for col, low in lowered.items():
            if low == name:
                return col
    return None


def suggest_schema(raw: pd.DataFrame) -> DatasetSchema:
    """Guess sensible column roles for an uploaded CSV.

    Every column is searchable by default (written as "column: value"
    lines), so facts in short columns such as a name, e-mail or skill list
    are not lost. Excluded: pandas index columns, columns that are mostly
    HTML markup, and the columns used as title, category or source, which
    are added to each chunk separately.
    """
    columns = list(raw.columns)
    title = _match_column(columns, _TITLE_NAMES)
    category = _match_column(columns, _CATEGORY_NAMES)
    source = _match_column(columns, _SOURCE_NAMES) or next(
        (c for c in columns if raw[c].dropna().astype(str).str.match(r"https?://\S+$").mean() > 0.8), None
    )

    def searchable(col: str) -> bool:
        if col in (title, category, source) or col.lower().startswith("unnamed:"):
            return False
        values = raw[col].dropna().astype(str)
        return values.empty or values.str.contains(_HTML).mean() < 0.5

    content = [c for c in columns if searchable(c)]
    if title is None and len(content) == 2 and _is_key_column(raw[content[0]]):
        # A two-column "Section, Details" / "Field, Value" layout, e.g. one CV
        # written as rows: the first column labels the second.
        title, content = content[0], content[1:]
    if not content:  # e.g. a one-column file: search that column
        content, title = [title or columns[0]], None if title == columns[0] else title
    return DatasetSchema(
        content_columns=tuple(content),
        title_column=title,
        category_column=category,
        source_column=source,
        title_label=title or "Title",
        # Several columns are written as "column: value" lines, which need no label.
        content_label=content[0] if len(content) == 1 else "",
    )


def _is_key_column(values: pd.Series) -> bool:
    """Short, unique labels such as "Name", "Education", "Skills"."""
    values = values.dropna().astype(str).str.strip()
    return len(values) > 1 and values.is_unique and values.str.len().mean() <= 30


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
