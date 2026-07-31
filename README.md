# CVPR 2019 Research Paper RAG API

A lightweight Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **FAISS**, **Sentence Transformers**, and **Groq**. The API answers questions over a curated set of CVPR 2019 research papers by retrieving relevant document passages before generating a response.

The goal of this project was not to build a production-ready RAG platform, but to implement the core retrieval pipeline with a clean, modular architecture that is easy to understand, test, and extend.

---

# Project Overview

Modern LLMs are powerful but are limited by the information they were trained on. Rather than relying entirely on the model's internal knowledge, this project retrieves relevant content from a document collection and uses that context to generate grounded responses.

The implementation covers the complete RAG workflow:

* PDF ingestion
* Text extraction
* Chunking
* Embedding generation
* Vector indexing
* Semantic retrieval
* Context-aware answer generation
* Source attribution

---

# Dataset

The project indexes five papers selected from the **CVPR 2019 Papers Dataset**.

The selected papers cover different areas of computer vision:

* Adversarial Robustness
* Self-Supervised Learning
* Graph Neural Networks
* Person Image Generation
* 3D Point Cloud Processing

I intentionally selected papers from different research domains instead of similar topics so that retrieval quality could be evaluated across semantically distinct documents.

---

# System Architecture

```
                        PDF Documents
                              │
                              ▼
                    PDF Text Extraction
                         (PyMuPDF)
                              │
                              ▼
                     Text Normalization
                              │
                              ▼
                 Sliding Window Chunking
              (500 words, 100 overlap)
                              │
                              ▼
            SentenceTransformer Embeddings
         (all-MiniLM-L6-v2, normalized)
                              │
                              ▼
                 FAISS Vector Index
               (IndexFlatIP, cosine)
──────────────────────────────────────────────────────────
                              │
                       User Question
                              │
                              ▼
                    Query Embedding
                              │
                              ▼
                Top-K Similarity Search
                              │
                              ▼
                 Retrieved Context Chunks
                              │
                              ▼
                 Prompt Construction
                              │
                              ▼
                  Groq LLM Inference
          (Llama-3.3-70B-Versatile)
                              │
                              ▼
                      Generated Answer
                              │
                              ▼
                 Source Attribution
```

---

# Design Decisions

Rather than placing all of the logic inside a single application file, I separated the project into small, focused components.

| Module          | Responsibility                          |
| --------------- | --------------------------------------- |
| `pdf_loader.py` | Extract text from PDF documents         |
| `chunker.py`    | Split documents into overlapping chunks |
| `embeddings.py` | Generate document and query embeddings  |
| `retriever.py`  | Perform semantic search using FAISS     |
| `generator.py`  | Build prompts and communicate with Groq |
| `pipeline.py`   | Coordinate retrieval and generation     |
| `main.py`       | Expose the FastAPI endpoints            |

This separation keeps each component independently testable and makes it easy to replace individual pieces. For example, switching to another vector database or LLM would require changes in only one module instead of the entire codebase.

---

# Indexing Pipeline

Index construction is performed offline.

```
PDFs
    │
    ▼
Extract Text
    │
    ▼
Chunk Documents
    │
    ▼
Generate Embeddings
    │
    ▼
Build FAISS Index
    │
    ▼
Persist Index + Metadata
```

The API loads the serialized index at startup, so embeddings are generated only once rather than on every request. This keeps inference lightweight and reduces response latency.

---

# Request Flow

Each API request follows the same sequence:

1. Generate an embedding for the user's question.
2. Retrieve the Top-K most relevant document chunks from FAISS.
3. Build a grounded prompt using the retrieved context.
4. Generate an answer with the Groq LLM.
5. Return both the answer and the supporting document references.

The service is intentionally stateless, making every request independent and simplifying deployment and scaling.

---

# Technology Choices

| Component       | Technology                     | Why                                                        |
| --------------- | ------------------------------ | ---------------------------------------------------------- |
| API             | FastAPI                        | Lightweight framework with automatic OpenAPI documentation |
| Embeddings      | Sentence Transformers          | Strong semantic retrieval performance with minimal setup   |
| Embedding Model | all-MiniLM-L6-v2               | Good balance between accuracy, speed, and memory usage     |
| Vector Store    | FAISS                          | Efficient in-memory similarity search for a small corpus   |
| LLM             | Groq (Llama-3.3-70B-Versatile) | Fast inference through an OpenAI-compatible API            |
| PDF Processing  | PyMuPDF                        | Reliable extraction from research papers                   |

---

# Project Structure

```
app/
│
├── main.py
├── config.py
├── schemas.py
│
├── rag/
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── retriever.py
│   ├── generator.py
│   └── pipeline.py
│
└── utils/
    └── helpers.py

scripts/
└── ingest.py

tests/
├── test_api.py
└── test_retrieval.py
```

---

# Running the Project

## Install dependencies

```
pip install -r requirements.txt
```

Create an environment file.

```
cp .env.example .env
```

Add your Groq API key.

---

## Build the vector index

```
python scripts/ingest.py
```

This script:

* Extracts text from the PDFs
* Splits documents into overlapping chunks
* Generates embeddings
* Builds the FAISS index
* Stores the index and metadata for inference

---

## Start the API

```
uvicorn app.main:app --reload
```

Interactive API documentation is available at:

```
http://localhost:8000/docs
```

---

# Example Request

**POST** `/ask`

```
{
    "question": "How does A-CNN process point clouds?"
}
```

Example response:

```
{
    "answer": "A-CNN introduces annular convolution to capture local geometric features in point clouds while preserving spatial relationships.",
    "sources": [
        {
            "paper": "A-CNN",
            "page": 4
        }
    ]
}
```

---

# Why These Design Choices?

### FAISS

The document collection is intentionally small, so an in-memory FAISS index provides fast retrieval without introducing the operational complexity of a separate vector database.

### Sentence Transformers

`all-MiniLM-L6-v2` provides strong semantic embeddings while remaining lightweight enough for local inference and quick indexing.

### Groq

Groq offers low-latency inference and exposes an OpenAI-compatible API, making the generation layer simple and easy to swap with another provider if needed.

### Separate Ingestion Pipeline

Keeping indexing separate from serving reduces API latency and avoids recomputing embeddings every time the application starts.

---

# Tradeoffs

To keep the implementation focused on the core RAG workflow and within the scope of the assessment, I made a few deliberate tradeoffs:

* Indexed five representative papers instead of the full CVPR 2019 dataset.
* Used dense vector retrieval without hybrid BM25 search.
* Did not add a reranking stage.
* Used fixed-size overlapping chunks instead of semantic chunking.
* Stored vectors in an in-memory FAISS index rather than an external vector database.
* Kept the service stateless with no conversation history.

These decisions reduce implementation complexity while still demonstrating the complete retrieval pipeline.

---

# What I'd Improve With More Time

If this were extended beyond the assessment, the next improvements I would prioritize are:

* Index the complete CVPR 2019 paper collection.
* Add hybrid retrieval (BM25 + dense vectors).
* Introduce a cross-encoder reranker to improve retrieval precision.
* Support metadata filtering and richer citations.
* Add retrieval evaluation metrics such as Recall@K and MRR.
* Containerize the application with Docker.
* Add CI/CD and broader automated test coverage.
* Add observability for latency and retrieval performance.

---

# Testing

Run all tests:

```
pytest
```

The test suite covers:

* Retrieval functionality
* FastAPI endpoints
* Request and response validation

---

# License

This project is released under the MIT License.
