
from pathlib import Path

from app.rag.document_loader import load_document
from app.rag.text_splitter import split_text
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import VectorStore


class RAGPipeline:
    """
    Document ingestion and semantic retrieval pipeline.
    """

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore(dimension=384)

    def ingest_document(self, file_path: str) -> int:
        document = load_document(file_path)

        chunks = split_text(
            document["text"],
            chunk_size=500,
            chunk_overlap=50
        )

        if not chunks:
            return 0

        embeddings = self.embedding_model.embed_texts(chunks)

        documents = [
            {
                "text": chunk,
                "source": document["source"]
            }
            for chunk in chunks
        ]

        self.vector_store.add_documents(
            embeddings,
            documents
        )

        return len(chunks)

    def ingest_directory(self, directory_path: str) -> int:
        directory = Path(directory_path)

        if not directory.exists():
            raise FileNotFoundError(
                f"Directory not found: {directory_path}"
            )

        if not directory.is_dir():
            raise ValueError("Path must be a directory.")

        supported_extensions = {".txt", ".md", ".pdf"}

        total_chunks = 0

        for file_path in sorted(directory.iterdir()):
            if (
                file_path.is_file()
                and file_path.suffix.lower() in supported_extensions
            ):
                total_chunks += self.ingest_document(
                    str(file_path)
                )

        return total_chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 3
    ) -> list[dict]:

        query_embedding = self.embedding_model.embed_text(query)

        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )
