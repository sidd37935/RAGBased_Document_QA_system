"""Small, UI-independent helpers (kept free of Streamlit so they are easy to unit test)."""

import os

SNIPPET_LEN = 280


def format_sources(docs, snippet_len: int = SNIPPET_LEN):
    """
    Turn retrieved LangChain Documents into UI-friendly source dicts.

    - PyPDFLoader stores 0-indexed pages, so we show page + 1 to humans.
    - Chunks from the same file/page are de-duplicated (first snippet wins).
    """
    sources, seen = [], set()
    for doc in docs or []:
        name = os.path.basename(str(doc.metadata.get("source", "document")))
        page = doc.metadata.get("page")
        page_label = page + 1 if isinstance(page, int) else "?"
        key = (name, page_label)
        if key in seen:
            continue
        seen.add(key)
        text = doc.page_content
        snippet = text[:snippet_len] + ("..." if len(text) > snippet_len else "")
        sources.append({"label": f"{name} · page {page_label}", "snippet": snippet})
    return sources


def trim_history(messages, max_messages: int = 6):
    """Keep only the last `max_messages` chat messages to save free-tier tokens."""
    return messages[-max_messages:] if max_messages > 0 else []


def friendly_error(exc: Exception) -> str:
    """Convert common LLM-provider failures into readable messages."""
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "rate_limit" in text:
        return "Groq's free-tier rate limit was hit. Wait a minute and try again, or pick a smaller model."
    if "401" in text or "invalid api key" in text or "authentication" in text:
        return "The Groq API key was rejected. Check that it is correct."
    if "decommissioned" in text or "model_not_found" in text or "does not exist" in text:
        return "This Groq model is no longer available. Pick another model in the sidebar."
    return f"Error generating response: {exc}"