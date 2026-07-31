from fastapi import FastAPI

from app.config import (
    API_TITLE,
    API_VERSION,
)

from app.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
)

from app.rag.pipeline import RAGPipeline


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
)

pipeline = RAGPipeline()


@app.get(
    "/",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check():
    """
    Health check endpoint.
    """
    return HealthResponse(
        status="healthy",
        version=API_VERSION,
    )


@app.post(
    "/ask",
    response_model=QueryResponse,
    tags=["RAG"],
)
def ask_question(request: QueryRequest):
    """
    Answer questions using Retrieval-Augmented Generation (RAG).
    """
    result = pipeline.ask(request.question)

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
    )