"""Visual building blocks shared by the pages.

Colours, fonts and radii come from .streamlit/config.toml. This module adds
the few components Streamlit has no native element for (page header, step
cards, citation chips, source cards). Any dataset or model text placed in
HTML is escaped first.
"""

from __future__ import annotations

import html
import re
from urllib.parse import urlparse

import streamlit as st

_CSS = """
<style>
.block-container {padding-top: 4.6rem; max-width: 1080px;}

/* Page header */
.hero {padding: 1.6rem 1.8rem; border-radius: 1rem; margin-bottom: 1.2rem;
  background: radial-gradient(120% 140% at 0% 0%, #EEF0FF 0%, #F7F7FB 55%, #FBFBFD 100%);
  border: 1px solid #E5E7EB;}
.hero .eyebrow {font-size: .75rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: #4F46E5;}
.hero .title {font-family: 'Plus Jakarta Sans', sans-serif; font-size: 2rem; font-weight: 800;
  color: #0F172A; line-height: 1.2; margin: .25rem 0 .4rem;}
.hero.compact {padding: 1rem 1.4rem;}
.hero.compact .title {font-size: 1.45rem; margin-bottom: 0;}
.hero.compact .chips {margin-top: .6rem;}
.hero .subtitle {color: #475569; font-size: .98rem; max-width: 760px; margin: 0;}
.chips {display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1rem;}
.chip {display: inline-flex; align-items: center; gap: .35rem; padding: .28rem .7rem; border-radius: 999px;
  background: #FFFFFF; border: 1px solid #E5E7EB; font-size: .8rem; color: #334155; font-weight: 500;}
.chip .dot {width: .45rem; height: .45rem; border-radius: 50%; background: #10B981;}

/* "How it works" steps */
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin: .4rem 0 1.4rem;}
.step {background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: .9rem; padding: 1rem 1.1rem;}
.step .num {display: inline-flex; width: 1.6rem; height: 1.6rem; border-radius: .5rem; align-items: center;
  justify-content: center; background: #EEF0FF; color: #4338CA; font-weight: 700; font-size: .85rem;}
.step .name {font-weight: 600; color: #0F172A; margin: .55rem 0 .2rem;}
.step .text {color: #64748B; font-size: .86rem; line-height: 1.45;}
.section-label {font-size: .78rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: #64748B; margin: .2rem 0 .5rem;}

/* Example-question cards (buttons inside the container keyed "examples") */
.st-key-examples button {min-height: 3.6rem; justify-content: flex-start; text-align: left;
  background: #FFFFFF; transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;}
.st-key-examples button:hover {border-color: #A5B4FC; box-shadow: 0 4px 14px rgba(79,70,229,.10);
  transform: translateY(-1px);}
.st-key-examples button p {white-space: normal; text-align: left;}

/* Answers */
.cite {display: inline-block; padding: 0 .38rem; margin: 0 .08rem; border-radius: .35rem;
  background: #EEF0FF; color: #4338CA; font-size: .74rem; font-weight: 600; line-height: 1.35rem;
  margin-right: 0;
  vertical-align: .08rem;}
.src-grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: .6rem;
  margin: .3rem 0 .6rem;}
.src-card {display: block; background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: .8rem;
  padding: .7rem .85rem; text-decoration: none !important; color: inherit !important;
  transition: border-color .15s ease, box-shadow .15s ease;}
a.src-card:hover {border-color: #A5B4FC; box-shadow: 0 4px 14px rgba(79,70,229,.10);}
.src-top {display: flex; align-items: center; gap: .4rem; font-size: .75rem; color: #64748B;}
.src-cat {padding: .05rem .45rem; border-radius: 999px; background: #F1F5F9; color: #475569;}
.src-title {font-size: .88rem; font-weight: 500; color: #0F172A; margin: .35rem 0 .25rem; line-height: 1.35;}
.src-link {font-size: .76rem; color: #4F46E5;}
.meta {font-size: .78rem; color: #94A3B8; margin-top: .2rem;}

/* Sidebar */
.status {display: flex; align-items: center; gap: .45rem; font-size: .8rem; color: #CBD5E1; margin: -.2rem 0 .4rem;}
.status .dot {width: .5rem; height: .5rem; border-radius: 50%;}
.status .ok {background: #34D399; box-shadow: 0 0 0 3px rgba(52,211,153,.18);}
.status .off {background: #F87171; box-shadow: 0 0 0 3px rgba(248,113,113,.18);}

@media (max-width: 800px) {.steps {grid-template-columns: 1fr;} .hero .title {font-size: 1.6rem;}}
</style>
"""


def inject_css() -> None:
    st.html(_CSS)


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def hero(eyebrow: str, title: str, subtitle_html: str, chips: list[str], compact: bool = False) -> None:
    """Page header. `subtitle_html` must already be escaped; chips are escaped here.
    `compact` drops the subtitle, e.g. once a conversation is under way."""
    chip_html = "".join(
        f'<span class="chip">{"<span class=dot></span>" if i == 0 else ""}{esc(c)}</span>'
        for i, c in enumerate(chips)
    )
    st.markdown(
        f'<div class="hero{" compact" if compact else ""}"><div class="eyebrow">{esc(eyebrow)}</div>'
        f'<div class="title">{esc(title)}</div>'
        + ("" if compact else f'<p class="subtitle">{subtitle_html}</p>')
        + f'<div class="chips">{chip_html}</div></div>',
        unsafe_allow_html=True,
    )


def steps(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="step"><span class="num">{i}</span><div class="name">{esc(name)}</div>'
        f'<div class="text">{esc(text)}</div></div>'
        for i, (name, text) in enumerate(items, start=1)
    )
    st.markdown(f'<div class="steps">{cards}</div>', unsafe_allow_html=True)


def section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{esc(text)}</div>', unsafe_allow_html=True)


def sidebar_status(ok: bool, text: str) -> None:
    st.sidebar.markdown(
        f'<div class="status"><span class="dot {"ok" if ok else "off"}"></span>{esc(text)}</div>',
        unsafe_allow_html=True,
    )


_CITATION = re.compile(r"\s*\[S(\d+)\]")


def answer_html(answer: str) -> str:
    """Escape the model's text (markdown still works) and turn [S1] tags into chips."""
    text = html.escape(answer, quote=False).replace("$", "\\$")
    return _CITATION.sub(r' <span class="cite">S\1</span>', text)


def source_cards(sources: list[dict]) -> None:
    """sources: dicts with tag, record_id, category, title, url."""
    cards = []
    for s in sources:
        category = f'<span class="src-cat">{esc(s["category"])}</span>' if s["category"] else ""
        top = f'<div class="src-top"><span class="cite">S{s["tag"]}</span>{category}<span>Record #{s["record_id"]}</span></div>'
        title = f'<div class="src-title">{esc(s["title"])}</div>' if s["title"] else ""
        url = s["url"] if s["url"].startswith(("http://", "https://")) else ""
        if url:
            domain = urlparse(url).netloc.lower().removeprefix("www.")
            cards.append(f'<a class="src-card" href="{esc(url)}" target="_blank" rel="noopener">{top}{title}'
                         f'<div class="src-link">{esc(domain)} ↗</div></a>')
        else:
            cards.append(f'<div class="src-card">{top}{title}</div>')
    st.markdown(f'<div class="src-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
