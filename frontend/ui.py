"""Pieces every screen shares: styles, safe text, chunk rows and error messages."""

import html

import streamlit as st

from api_client import ApiError

STYLES = """
<style>
  .block-container { max-width: 1280px; padding-top: 4rem; }
  .reading { font-family: Charter, "Bitstream Charter", "Iowan Old Style", Georgia, serif;
             font-size: 1.05rem; line-height: 1.65;
             white-space: pre-wrap; overflow-wrap: anywhere; }
  .answer { font-size: 1.25rem; }
  .source { background: #fff0a0; border-radius: 6px; padding: 8px 12px; }
  .cite { background: #2b4acb; color: #fff; border-radius: 4px; padding: 0 6px;
          font: 700 0.75rem system-ui, sans-serif; vertical-align: 2px; }
  .query { border-left: 4px solid #2b4acb; background: #fff; padding: 8px 12px;
           white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
"""

_MARKDOWN_SPECIALS = str.maketrans({c: "\\" + c for c in "\\`*_[]<>#|~$!:"})


def plain(text: str) -> str:
    """Make text safe to put in Markdown, so a file name or document cannot format the page."""
    return " ".join(str(text).split()).translate(_MARKDOWN_SPECIALS)


def block(text: str, css_class: str = "reading", inner: str | None = None) -> None:
    """Show text exactly as it is. Documents and model output are never read as HTML."""
    body = html.escape(text) if inner is None else inner
    st.html(f'<div class="{css_class}">{body}</div>')


def show_error(error: ApiError) -> None:
    st.error(plain(str(error)))


def chunk_row(
    rank: int | str,
    document: str,
    text: str | None,
    *,
    pages: list[int] | None = None,
    tokens: int | None = None,
    tags: list[str] | None = None,
) -> None:
    """One chunk as a row that opens to show its full text."""
    facts = [f"**{rank}**", f"**{plain(document)}**"]
    if pages:
        facts.append("page " + ", ".join(str(page) for page in pages))
    if tokens is not None:
        facts.append(f"{tokens} tokens")
    facts += tags or []
    excerpt = plain(text[:80]) + ("…" if len(text) > 80 else "") if text else ""
    with st.expander(" · ".join(facts) + (f"  \n{excerpt}" if excerpt else "")):
        if text is None:
            st.caption("The document was deleted, so its text is gone.")
        else:
            block(text)
