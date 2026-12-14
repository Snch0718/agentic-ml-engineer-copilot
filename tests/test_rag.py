
import pytest

from app.rag.document_loader import load_document
from app.rag.text_splitter import split_text
from app.rag.embeddings import EmbeddingModel
from app.rag.vector_store import VectorStore
from app.rag.pipeline import RAGPipeline
from app.rag.rag_tools import search_knowledge_base


def test_load_txt_document(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Machine learning is interesting.", encoding="utf-8")

    result = load_document(str(file_path))

    assert result["source"] == "sample.txt"
    assert result["text"] == "Machine learning is interesting."


def test_load_markdown_document(tmp_path):
    file_path = tmp_path / "notes.md"
    file_path.write_text("# RAG\nRetrieval augmented generation.", encoding="utf-8")

    result = load_document(str(file_path))

    assert result["source"] == "notes.md"
    assert "Retrieval augmented generation" in result["text"]


def test_missing_document():
    with pytest.raises(FileNotFoundError):
        load_document("missing.txt")


def test_unsupported_file_format(tmp_path):
    file_path = tmp_path / "sample.docx"
    file_path.write_text("Some content", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(str(file_path))


def test_empty_document(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="no extractable text"):
        load_document(str(file_path))


#----------------------------------
# Text Splitter Tests
#----------------------------------


def test_split_text_returns_multiple_chunks():
    text = "A" * 1200

    chunks = split_text(
        text,
        chunk_size=500,
        chunk_overlap=50
    )

    assert len(chunks) == 3


def test_split_text_preserves_overlap():
    text = "A" * 1000

    chunks = split_text(
        text,
        chunk_size=500,
        chunk_overlap=50
    )

    assert chunks[0][-50:] == chunks[1][:50]


def test_split_text_empty_input():
    assert split_text("") == []


def test_split_text_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text("Hello world", chunk_size=0)


def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text(
            "Hello world",
            chunk_size=100,
            chunk_overlap=100
        )


def test_split_text_rejects_non_string():
    with pytest.raises(TypeError):
        split_text(123)


def test_split_text_preserves_word_boundaries():
    text = (
        "Machine learning models learn patterns from data. "
        "Random forests combine multiple decision trees. "
        "Logistic regression is used for classification."
    )

    chunks = split_text(text, chunk_size=70, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert all(not chunk.startswith(" ") for chunk in chunks)


def test_split_text_splits_oversized_paragraph():
    text = " ".join(
        ["Machine learning models are useful."]
        * 20
    )

    chunks = split_text(text, chunk_size=100, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_split_text_handles_long_sentence():
    text = " ".join(["learning"] * 100)

    chunks = split_text(text, chunk_size=80, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk) <= 80 for chunk in chunks)


def test_split_text_handles_continuous_text():
    text = "A" * 1200

    chunks = split_text(text, chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 3
    assert chunks[0][-50:] == chunks[1][:50]




def test_embedding_model_generates_vector():
    model = EmbeddingModel()

    embedding = model.embed_text(
        "Machine learning is a branch of artificial intelligence."
    )

    assert len(embedding) == 384
    assert all(isinstance(value, float) for value in embedding)


def test_embedding_model_generates_multiple_vectors():
    model = EmbeddingModel()

    embeddings = model.embed_texts([
        "Machine learning",
        "Deep learning"
    ])

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384
    assert len(embeddings[1]) == 384


def test_embedding_model_rejects_empty_text():
    model = EmbeddingModel()

    with pytest.raises(ValueError):
        model.embed_text("")


def test_embedding_model_rejects_empty_list():
    model = EmbeddingModel()

    with pytest.raises(ValueError):
        model.embed_texts([])


def test_vector_store_adds_documents():
    store = VectorStore(dimension=3)

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ]

    documents = [
        {"text": "Random Forest algorithm", "source": "ml.txt"},
        {"text": "Neural networks", "source": "dl.txt"}
    ]

    store.add_documents(embeddings, documents)

    assert store.index.ntotal == 2
    assert len(store.documents) == 2


def test_vector_store_search_returns_most_similar():
    store = VectorStore(dimension=3)

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]

    documents = [
        {"text": "Random Forest", "source": "ml.txt"},
        {"text": "Neural Networks", "source": "dl.txt"},
        {"text": "Database Systems", "source": "db.txt"}
    ]

    store.add_documents(embeddings, documents)

    results = store.search(
        [0.9, 0.1, 0.0],
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["text"] == "Random Forest"
    assert results[0]["source"] == "ml.txt"
    assert results[0]["score"] > results[1]["score"]


def test_vector_store_returns_empty_when_no_documents():
    store = VectorStore(dimension=3)

    results = store.search([1.0, 0.0, 0.0])

    assert results == []


def test_vector_store_rejects_mismatched_lengths():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add_documents(
            [[1.0, 0.0, 0.0]],
            []
        )


def test_vector_store_rejects_invalid_dimension():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add_documents(
            [[1.0, 0.0]],
            [{"text": "Example", "source": "test.txt"}]
        )


def test_vector_store_rejects_invalid_top_k():
    store = VectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], top_k=0)


def test_rag_pipeline_ingests_and_retrieves_document(tmp_path):
    document = tmp_path / "ml_notes.txt"

    document.write_text(
        "Random Forest combines multiple decision trees "
        "to improve prediction performance.",
        encoding="utf-8"
    )

    pipeline = RAGPipeline()

    chunks_added = pipeline.ingest_document(str(document))

    assert chunks_added >= 1

    results = pipeline.retrieve(
        "Which algorithm combines decision trees?",
        top_k=1
    )

    assert len(results) == 1
    assert "Random Forest" in results[0]["text"]
    assert results[0]["source"] == "ml_notes.txt"


def test_rag_pipeline_ingests_directory(tmp_path):
    document1 = tmp_path / "notes1.txt"
    document2 = tmp_path / "notes2.md"

    document1.write_text(
        "Logistic Regression is a classification algorithm.",
        encoding="utf-8"
    )

    document2.write_text(
        "Neural networks contain multiple layers.",
        encoding="utf-8"
    )

    pipeline = RAGPipeline()

    chunks_added = pipeline.ingest_directory(str(tmp_path))

    assert chunks_added == 2
    assert pipeline.vector_store.index.ntotal == 2


def test_rag_pipeline_rejects_missing_directory():
    pipeline = RAGPipeline()

    with pytest.raises(FileNotFoundError):
        pipeline.ingest_directory("missing_directory")


def test_search_knowledge_base_returns_results(tmp_path, monkeypatch):
    from app.rag import rag_tools

    class FakeRAGPipeline:
        def ingest_directory(self, directory_path):
            return 2

        def retrieve(self, question, top_k):
            return [
                {
                    "text": "Random Forest combines multiple decision trees.",
                    "source": "ml_notes.md",
                    "score": 0.85
                }
            ]

    monkeypatch.setattr(
        rag_tools,
        "RAGPipeline",
        FakeRAGPipeline
    )

    result = search_knowledge_base(
        "What is Random Forest?",
        str(tmp_path)
    )

    assert result["chunks_indexed"] == 2
    assert len(result["results"]) == 1
    assert result["results"][0]["source"] == "ml_notes.md"


def test_search_knowledge_base_rejects_empty_question():
    with pytest.raises(ValueError):
        search_knowledge_base("")


def test_search_knowledge_base_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        search_knowledge_base(
            "What is machine learning?",
            top_k=0
        )
