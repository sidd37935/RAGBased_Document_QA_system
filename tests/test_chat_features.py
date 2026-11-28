from langchain_core.documents import Document

from src.chat_features import parse_insights, sample_text

GOOD = """SUMMARY:
This report lists Azure security findings.
It also gives fixes.
QUESTIONS:
- What is the TDE protector issue?
- Which resources are affected?
1. How do I fix it?
* What is the severity of the findings?
- extra fifth question here?
"""


def test_parse_insights_happy_path():
    out = parse_insights(GOOD)
    assert out["summary"].startswith("This report lists Azure")
    assert len(out["questions"]) == 4
    assert out["questions"][0] == "What is the TDE protector issue?"
    assert out["questions"][2] == "How do I fix it?"


def test_parse_insights_handles_garbage():
    assert parse_insights("") == {"summary": "", "questions": []}
    assert parse_insights(None) == {"summary": "", "questions": []}
    assert parse_insights("random text without format")["questions"] == []


def test_sample_text_spreads_across_document():
    docs = [Document(page_content=f"chunk-{i}") for i in range(40)]
    text = sample_text(docs, max_chunks=4)
    assert "chunk-0" in text and "chunk-30" in text


def test_sample_text_respects_char_limit_and_empty():
    docs = [Document(page_content="x" * 5000) for _ in range(5)]
    assert len(sample_text(docs, max_chars=1000)) == 1000
    assert sample_text([]) == ""