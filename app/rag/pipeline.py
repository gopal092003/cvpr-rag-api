from app.rag.retriever import Retriever
from app.rag.generator import Generator


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.
    """

    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def ask(self, question: str) -> dict:
        """
        Answer a question using retrieval followed by generation.

        Returns:
            {
                "answer": "...",
                "sources": [
                    {
                        "paper": "...",
                        "page": 4
                    }
                ]
            }
        """

        # Retrieve relevant chunks
        retrieved_chunks = self.retriever.retrieve(question)

        # Generate answer
        answer = self.generator.generate(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        # Remove duplicate sources while preserving order
        seen = set()
        sources = []

        for chunk in retrieved_chunks:
            source = (chunk["paper"], chunk["page"])

            if source not in seen:
                seen.add(source)

                sources.append(
                    {
                        "paper": chunk["paper"],
                        "page": chunk["page"],
                    }
                )

        return {
            "answer": answer,
            "sources": sources,
        }