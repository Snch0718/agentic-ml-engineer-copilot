
from app.rag.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()

    documents_path = "knowledge_base/documents"

    print("INGESTING DOCUMENTS...")

    chunks_added = pipeline.ingest_directory(documents_path)

    print(f"\nTotal chunks indexed: {chunks_added}")

    questions = [
        "What is Random Forest?",
        "How do we prevent data leakage?",
        "Which metrics evaluate classification models?",
        "What is the difference between classification and regression?"
    ]

    for question in questions:
        print("\n" + "=" * 60)
        print(f"QUESTION: {question}")
        print("=" * 60)

        results = pipeline.retrieve(question, top_k=2)

        for i, result in enumerate(results, start=1):
            print(f"\nResult {i}")
            print(f"Source: {result['source']}")
            print(f"Similarity: {result['score']:.4f}")
            print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()
