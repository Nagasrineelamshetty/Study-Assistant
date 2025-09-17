"""
embedder.py
Centralized embedding functions for text (and optional image/text via CLIP).
"""

from typing import List, Union, Optional
import numpy as np
import torch

from sentence_transformers import SentenceTransformer

# Optional: use CLIP from image_processor for cross-modal embeddings
try:
    from app.services.image_processor import get_image_embedding, get_text_embedding
    _clip_available = True
except Exception:
    _clip_available = False

# ------------------------------
# Load SentenceTransformer model
# ------------------------------
_device = "cuda" if torch.cuda.is_available() else "cpu"

# Pick a small, fast model for hackathon
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_model: Optional[SentenceTransformer] = None


def _load_model():
    """Lazy-load the sentence-transformers model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME, device=_device)


def embed_text(texts: Union[str, List[str]]) -> np.ndarray:
    """
    Creates embeddings for text using SentenceTransformers.
    Args:
        texts: a single string or list of strings
    Returns:
        np.ndarray of shape (n, d)
    """
    _load_model()
    if isinstance(texts, str):
        texts = [texts]

    embeddings = _model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings


def embed_image(image_path: str) -> np.ndarray:
    """
    Embeds an image using CLIP (requires image_processor.py).
    Args:
        image_path: path to image file
    Returns:
        np.ndarray of shape (d,)
    """
    if not _clip_available:
        raise RuntimeError("CLIP embedding not available; install and import image_processor first.")
    emb = get_image_embedding(image_path)
    return emb.numpy()


def embed_text_clip(text: str) -> np.ndarray:
    """
    Embeds text using CLIP text encoder (requires image_processor.py).
    Args:
        text: text string
    Returns:
        np.ndarray of shape (d,)
    """
    if not _clip_available:
        raise RuntimeError("CLIP embedding not available; install and import image_processor first.")
    emb = get_text_embedding(text)
    return emb.numpy()


if __name__ == "__main__":
    # Quick test of text embedding
    sentences = ["This is a test.", "Another sentence."]
    text_embs = embed_text(sentences)
    print("Sentence embeddings shape:", text_embs.shape)

    if _clip_available:
        # Quick test of CLIP embedding
        from pathlib import Path
        sample_img = Path(__file__).parent.parent.parent / "demo" / "sample.jpg"
        if sample_img.exists():
            img_emb = embed_image(str(sample_img))
            print("Image embedding shape:", img_emb.shape)
