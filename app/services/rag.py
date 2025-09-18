"""
rag.py
Retrieval-Augmented Generation utilities.
Integrates FAISS vector store with embedding model to retrieve relevant chunks.
"""
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from typing import List, Dict, Any
from app.embeddings.embedder import embed_text
from app.vectorstore.faiss_store import FAISSStore

class RAGPipeline:
    def __init__(self, dim: int = 384, k: int = 5):
        """
        Args:
            dim: Embedding dimension (e.g. 384 for MiniLM).
            k: Default number of retrievals.
        """
        self.store = FAISSStore(dim=dim)
        self.k = k

    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]]):
        """
        Embed and store new text chunks with metadata.
        """
        embeddings = embed_text(texts)
        self.store.add_items(embeddings, metadatas)
        self.store.save()

    def retrieve(self, query: str, k: int = None) -> List[Dict[str, Any]]:
        """
        Given a user query, embed and search for top-k relevant chunks.
        Returns:
            List of dicts with 'distance' and 'metadata'.
        """
        if k is None:
            k = self.k
        q_emb = embed_text(query)[0]
        results = self.store.search(q_emb, k=k)
        # Return as a list of dicts with distance+metadata
        return [{"distance": d, "metadata": m} for d, m in results]

    def build_context(self, query: str, k: int = None) -> str:
        """
        Builds a context string from retrieved chunks.
        Returns a single string containing concatenated top-k texts.
        """
        hits = self.retrieve(query, k=k)
        texts = [hit["metadata"].get("text", "") for hit in hits]
        context = "\n\n".join(texts)
        return context

    def answer_with_context(self, query: str, llm_callable, k: int = None) -> str:
        """
        Use retrieved context + a user-provided LLM to generate an answer.
        llm_callable: a function that takes a prompt string and returns an answer string.
        """
        context = self.build_context(query, k=k)
        prompt = f"Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer:"
        answer = llm_callable(prompt)
        return answer


if __name__ == "__main__":
    # Quick demo (no real LLM here)
    rag = RAGPipeline(dim=384, k=2)

    # 1. Add some documents
    docs = [
        "Hugging Face Transformers are used for text.",
        "CLIP is used for image-text understanding.",
        "Whisper is used for speech transcription."
    ]
    metas = [{"source": "pdf", "text": t} for t in docs]
    rag.add_documents(docs, metas)

    # 2. Retrieve context for a question
    question = "Which library handles images?"
    context = rag.build_context(question)
    print("Retrieved context:\n", context)

    # 3. Fake LLM just echoes context+question
    def fake_llm(prompt: str) -> str:
        return "Pretend answer based on context"

    ans = rag.answer_with_context(question, fake_llm)
    print("Answer:\n", ans)
