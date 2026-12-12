"""Shared, cached resources for the Streamlit pages."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from rag import config
from rag.data_loader import UTD_FAQ_SCHEMA, load_builtin_dataset
from rag.llm import GroqLLM, LLMError
from rag.pipeline import RAGPipeline

load_dotenv(config.PROJECT_ROOT / ".env")

BUILTIN_DATASET_NAME = "UT Dallas Student FAQ"


@st.cache_resource(show_spinner="Loading the dataset and building the FAISS index…")
def builtin_pipeline() -> tuple[RAGPipeline, dict]:
    records, report = load_builtin_dataset()
    pipeline = RAGPipeline.from_records(
        records, UTD_FAQ_SCHEMA, BUILTIN_DATASET_NAME, index_dir=config.INDEX_DIR
    )
    return pipeline, report.as_dict()


def active_dataset() -> tuple[RAGPipeline | None, dict | None]:
    """The pipeline the chat should use: the uploaded dataset if one is
    selected and built, otherwise the built-in dataset."""
    if st.session_state.get("dataset_choice") == "upload":
        custom = st.session_state.get("custom_dataset")
        return (custom["pipeline"], custom["report"]) if custom else (None, None)
    return builtin_pipeline()


def groq_api_key() -> str | None:
    """Key from the environment / .env, Streamlit secrets, or the sidebar field."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY")
        except FileNotFoundError:
            key = None
        except Exception:  # no secrets file configured
            key = None
    return key or st.session_state.get("groq_api_key_input") or None


@st.cache_resource(show_spinner=False)
def groq_llm(api_key: str) -> GroqLLM:
    return GroqLLM(api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def available_models(api_key: str) -> tuple[list[str], str | None]:
    try:
        return groq_llm(api_key).available_models(), None
    except LLMError as exc:
        return [], str(exc)
