
from app.rag.pipeline import RAGPipeline


def search_knowledge_base(
    question: str,
    directory_path: str = "knowledge_base/documents",
    top_k: int = 3
) -> dict:
    """
    Search the local knowledge base for relevant information.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    pipeline = RAGPipeline()

    chunks_indexed = pipeline.ingest_directory(directory_path)

    results = pipeline.retrieve(
        question,
        top_k=top_k
    )

    return {
        "question": question,
        "chunks_indexed": chunks_indexed,
        "results": results
    }
