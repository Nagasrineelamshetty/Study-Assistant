"""
faiss_store.py
A lightweight FAISS-based vector store with metadata support.
"""

from typing import List, Dict, Any, Optional, Tuple
import os
import json
import numpy as np
import faiss

class FAISSStore:
    def __init__(self, dim: int, index_path: str = "data/processed/faiss.index", meta_path: str = "data/processed/faiss_meta.json"):
        """
        Initializes a FAISS index and metadata store.
        Args:
            dim: Dimension of your embeddings (e.g., 384 for all-MiniLM-L6-v2).
            index_path: Where to save/load FAISS index.
            meta_path: Where to save/load metadata JSON.
        """
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path

        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatL2(dim)  # simple L2 index
            self.metadata: List[Dict[str, Any]] = []

    def add_items(self, vectors: np.ndarray, metadatas: List[Dict[str, Any]]):
        """
        Adds vectors + metadata to the FAISS index.
        Args:
            vectors: np.ndarray of shape (n, dim)
            metadatas: list of dict metadata (one per vector)
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Vector dimension {vectors.shape[1]} does not match index dim {self.dim}")
        if len(metadatas) != vectors.shape[0]:
            raise ValueError("Number of metadata entries must match number of vectors")

        self.index.add(vectors.astype("float32"))
        self.metadata.extend(metadatas)

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Searches the FAISS index for nearest neighbors.
        Args:
            query_vector: np.ndarray shape (dim,) or (1, dim)
            k: number of results
        Returns:
            List of (distance, metadata) for top-k matches.
        """
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        distances, indices = self.index.search(query_vector.astype("float32"), k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            results.append((float(dist), self.metadata[idx]))
        return results

    def save(self):
        """Saves FAISS index and metadata to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def reset(self):
        """Clears index and metadata."""
        self.index = faiss.IndexFlatL2(self.dim)
        self.metadata = []


if __name__ == "__main__":
    # Quick test
    from app.embeddings.embedder import embed_text
    store = FAISSStore(dim=384)  # all-MiniLM-L6-v2 has dim=384
    vectors = embed_text(["This is fire", "This is smoke"])
    metas = [{"source": "pdf", "text": "This is fire"},
             {"source": "pdf", "text": "This is smoke"}]
    store.add_items(vectors, metas)
    query = embed_text("fire")[0]
    results = store.search(query, k=2)
    print("Search results:", results)
    store.save()
