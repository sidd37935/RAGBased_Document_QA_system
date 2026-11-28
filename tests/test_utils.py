from langchain_core.documents import Document

from src.utils import format_sources, friendly_error, trim_history


def _doc(text, page, source="/tmp/abc123.pdf"):
    return Document(page_content=text, metadata={"page": page, "source": source})


def test_page_numbers_are_one_indexed():
    out = format_sources([_doc("hello", 0, "report.pdf")])
    assert out[0]["label"] == "report.pdf · page 1"


def test_sources_are_deduplicated_per_page():
    docs = [_doc("a", 2, "r.pdf"), _doc("b", 2, "r.pdf"), _doc("c", 3, "r.pdf")]
    assert [s["label"] for s in format_sources(docs)] == ["r.pdf · page 3", "r.pdf · page 4"]


def test_long_snippets_are_truncated():
    out = format_sources([_doc("x" * 500, 0)], snippet_len=100)
    assert out[0]["snippet"].endswith("...") and len(out[0]["snippet"]) == 103


def test_missing_page_metadata_does_not_crash():
    out = format_sources([Document(page_content="t", metadata={})])
    assert out[0]["label"] == "document · page ?"


def test_trim_history_keeps_latest():
    assert trim_history(list(range(10)), 4) == [6, 7, 8, 9]
    assert trim_history([1, 2], 0) == []


def test_friendly_error_rate_limit():
    assert "rate limit" in friendly_error(Exception("Error code: 429 rate_limit_exceeded")).lower()