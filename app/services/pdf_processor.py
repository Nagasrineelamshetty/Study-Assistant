"""
pdf_processor.py
Extracts text from PDF files and optionally chunks it.
"""

import os
from typing import List
import fitz  # PyMuPDF
from pathlib import Path

# Optional fallback
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF using PyMuPDF (fitz).
    Args:
        pdf_path: path to the PDF file
    Returns:
        Full text string from all pages
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text("text") + "\n"
    except Exception as e:
        # fallback to pypdf
        if PdfReader:
            reader = PdfReader(pdf_path)
            for page in reader.pages:
                text += page.extract_text() or ""
        else:
            raise RuntimeError(f"Could not extract PDF text: {e}")

    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Splits text into overlapping chunks for embedding or summarization.
    Args:
        text: the large string to chunk
        chunk_size: characters per chunk
        overlap: overlap between chunks in characters
    Returns:
        List of text chunks
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap  # move with overlap
        if start < 0:
            start = 0

    return chunks


if __name__ == "__main__":
    # Quick test
    sample_pdf = Path(__file__).parent.parent.parent / "demo" / "sample.pdf"
    if sample_pdf.exists():
        pdf_text = extract_text_from_pdf(str(sample_pdf))
        print("Extracted text length:", len(pdf_text))
        chunks = chunk_text(pdf_text)
        print(f"Created {len(chunks)} chunks. First chunk:\n", chunks[0][:300])
    else:
        print("No sample.pdf found. Put one in /demo to test.")
