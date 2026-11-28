import pytest
from fpdf import FPDF

from src.document_loader import process_and_split_pdf


def _make_pdf(pages):
    pdf = FPDF()
    for text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def test_splits_pdf_and_stamps_filename():
    data = _make_pdf(["Alpha beta gamma. " * 80, "Second page content. " * 80])
    splits, n_pages = process_and_split_pdf(data, chunk_size=300, chunk_overlap=30, display_name="my.pdf")
    assert n_pages == 2
    assert len(splits) > 2
    assert all(d.metadata["source"] == "my.pdf" for d in splits)
    assert {d.metadata["page"] for d in splits} == {0, 1}


def test_chunks_respect_size_limit():
    data = _make_pdf(["word " * 500])
    splits, _ = process_and_split_pdf(data, chunk_size=200, chunk_overlap=20)
    assert all(len(d.page_content) <= 200 for d in splits)


def test_invalid_pdf_raises():
    with pytest.raises(Exception):
        process_and_split_pdf(b"not a pdf")