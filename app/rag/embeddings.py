
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Generate semantic embeddings using a local
    Sentence Transformers model.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding.tolist()

    def embed_texts(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        if not texts:
            raise ValueError("Texts list cannot be empty.")

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True
        )

        return embeddings.tolist()
