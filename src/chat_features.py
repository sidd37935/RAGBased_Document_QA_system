"""
Chat-experience helpers: a short document summary and suggested starter questions.
"""

import re

INSIGHTS_PROMPT = """You are helping a user explore a document. Based ONLY on the excerpts below, write:

1. A 3-4 sentence summary of what the document is about.
2. Exactly 4 short, specific questions a user could ask about it.

Write in the same language as the excerpts. Use EXACTLY this format and nothing else:

SUMMARY:
<summary text>
QUESTIONS:
- <question 1>
- <question 2>
- <question 3>
- <question 4>

EXCERPTS:
{excerpts}
"""


def sample_text(splits, max_chars: int = 6000, max_chunks: int = 8) -> str:
    """Pick evenly spaced chunks so the sample covers the whole document, not just page 1."""
    if not splits:
        return ""
    step = max(1, len(splits) // max_chunks)
    picked = splits[::step][:max_chunks]
    return "\n\n".join(d.page_content.strip() for d in picked)[:max_chars]


def parse_insights(text: str, max_questions: int = 4) -> dict:
    """Parse the model's 'SUMMARY: ... QUESTIONS: - ...' reply. Never raises."""
    summary, body = "", text or ""
    m = re.search(r"SUMMARY:\s*(.*?)\s*QUESTIONS:\s*(.*)", body, re.S | re.I)
    if m:
        summary, body = m.group(1).strip(), m.group(2)

    questions = []
    for line in body.splitlines():
        line = line.strip()
        cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)
        if cleaned != line and len(cleaned) > 5:  # only bullet / numbered lines count
            questions.append(cleaned)
    return {"summary": summary, "questions": questions[:max_questions]}


def generate_doc_insights(splits, groq_api_key: str, model_name: str) -> dict:
    """
    One small LLM call -> {"summary": str, "questions": [str, ...]}.
    Any failure (rate limit, network, bad format) returns empty insights, so a problem here
    can never block document processing.
    """
    try:
        from langchain_groq import ChatGroq

        excerpts = sample_text(splits)
        if not excerpts:
            return {"summary": "", "questions": []}
        llm = ChatGroq(groq_api_key=groq_api_key, model_name=model_name,
                       temperature=0.3, max_retries=1)
        reply = llm.invoke(INSIGHTS_PROMPT.format(excerpts=excerpts))
        return parse_insights(reply.content if isinstance(reply.content, str) else str(reply.content))
    except Exception:
        return {"summary": "", "questions": []}