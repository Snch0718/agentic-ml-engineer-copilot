
import faiss
import numpy as np


class VectorStore:
    """
    Store document embeddings and retrieve similar chunks
    using FAISS.
    """

    def __init__(self, dimension: int = 384):
        if dimension <= 0:
            raise ValueError("Dimension must be positive.")

        self.dimension = dimension

        # Inner product search on normalized vectors
        # is equivalent to cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)

        # Keep original document information.
        self.documents = []

    def add_documents(
        self,
        embeddings: list[list[float]],
        documents: list[dict]
    ):
        if len(embeddings) != len(documents):
            raise ValueError(
                "Embeddings and documents must have equal lengths."
            )

        if not embeddings:
            raise ValueError("Cannot add empty documents.")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Embeddings must have dimension {self.dimension}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Embeddings cannot be zero vectors.")

        if not all(
            isinstance(doc, dict)
            and isinstance(doc.get("text"), str)
            and doc["text"].strip()
            and isinstance(doc.get("source"), str)
            and doc["source"].strip()
            for doc in documents
        ):
            raise ValueError(
                "Each document must contain non-empty text and source."
            )

        # Normalize vectors before adding them.
        faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.documents.extend(documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(
            [query_embedding],
            dtype=np.float32
        )

        if query.shape != (1, self.dimension):
            raise ValueError(
                f"Query embedding must have dimension {self.dimension}."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query embedding must contain finite values.")

        if np.linalg.norm(query) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        faiss.normalize_L2(query)

        scores, indices = self.index.search(
            query,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            result = self.documents[int(index)].copy()
            result["score"] = float(score)

            results.append(result)

        return results
