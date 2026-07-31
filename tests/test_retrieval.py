from app.rag.retriever import Retriever


def test_retrieval():
    """
    Test that retrieval returns relevant chunks.
    """

    retriever = Retriever()

    results = retriever.retrieve(
        "How does A-CNN process point clouds?"
    )

    assert len(results) > 0

    assert isinstance(results, list)

    assert "paper" in results[0]

    assert "text" in results[0]

    assert "page" in results[0]

    print("\nRetrieved Results:\n")

    for result in results:
        print(
            f"{result['paper']} | "
            f"Page {result['page']} | "
            f"Score: {result['score']:.4f}"
        )