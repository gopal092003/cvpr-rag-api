from typing import List

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """
    Request body for the /ask endpoint.
    """
    question: str = Field(
        ...,
        min_length=3,
        example="How does A-CNN process point clouds?"
    )


class Source(BaseModel):
    """
    Source document returned with the answer.
    """
    paper: str
    page: int


class QueryResponse(BaseModel):
    """
    Response returned by the /ask endpoint.
    """
    answer: str
    sources: List[Source]


class HealthResponse(BaseModel):
    """
    Response for the health check endpoint.
    """
    status: str
    version: str