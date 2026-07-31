import faiss
import numpy as np

from app.config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    TOP_K,
)

from app.rag.embeddings import EmbeddingModel
from app.utils.helpers import load_pickle


class Retriever:
    """
    Retrieves the most relevant document chunks using FAISS.
    """

    def __init__(self):
        self.embedder = EmbeddingModel()

        self.index = faiss.read_index(str(FAISS_INDEX_PATH))

        self.metadata = load_pickle(METADATA_PATH)

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
    ) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.
        """

        query_embedding = self.embedder.embed_query(query)

        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results = []

        for score, idx in zip(distances[0], indices[0]):

            if idx == -1:
                continue

            chunk = self.metadata[idx].copy()

            chunk["score"] = float(score)

            results.append(chunk)

        return results