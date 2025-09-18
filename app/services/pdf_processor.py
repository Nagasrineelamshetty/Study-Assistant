"""
pdf_processor.py
Extracts text from PDF files and optionally chunks it.
More robust error handling and logging added.
"""

import os
from typing import List
from pathlib import Path
import logging

# Setup simple logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# Primary PDF library
import fitz  # PyMuPDF

# Optional fallback
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts text from a PDF using PyMuPDF (fitz).
    Falls back to PyPDF if PyMuPDF fails.
    Args:
        pdf_path: path to the PDF file
    Returns:
        Full text string from all pages
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text = ""
    logging.info(f"Extracting text from: {pdf_path}")

    # Try PyMuPDF
    try:
        with fitz.open(pdf_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                if page_text.strip():
                    text += page_text + "\n"
                else:
                    logging.warning(f"No text extracted from page {page_num}")
    except Exception as e:
        logging.error(f"PyMuPDF failed: {e}")
        if PdfReader:
            logging.info("Falling back to PyPDF...")
            try:
                reader = PdfReader(pdf_path)
                for page_num, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        text += page_text + "\n"
                    else:
                        logging.warning(f"No text extracted from page {page_num} (fallback)")
            except Exception as e2:
                raise RuntimeError(f"Could not extract PDF text even with fallback: {e2}")
        else:
            raise RuntimeError("Neither PyMuPDF nor PyPDF could extract text.")

    text = text.strip()
    if not text:
        logging.warning("No text extracted from the PDF at all.")
    else:
        logging.info(f"Extracted {len(text)} characters from PDF.")
    return text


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
        logging.warning("No text provided to chunk_text.")
        return []

    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0

    logging.info(f"Chunked text into {len(chunks)} pieces (size={chunk_size}, overlap={overlap}).")
    return chunks


if __name__ == "__main__":
    # Quick test – looks for demo/sample.pdf 3 levels up
    sample_pdf = Path(__file__).resolve().parents[2] / "demo" / "sample.pdf"
    if sample_pdf.exists():
        logging.info(f"Found sample PDF at: {sample_pdf}")
        pdf_text = extract_text_from_pdf(str(sample_pdf))
        chunks = chunk_text(pdf_text)
        print(f"Extracted text length: {len(pdf_text)}")
        print(f"Created {len(chunks)} chunks. First chunk:\n", chunks[0][:300])
    else:
        logging.warning("No sample.pdf found. Put one in /demo to test.")
