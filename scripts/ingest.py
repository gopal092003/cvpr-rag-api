from app.config import (
    PAPERS_DIR,
    PROCESSED_DIR,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    CHUNKS_PATH,
)

from app.rag.pdf_loader import load_pdf
from app.rag.chunker import chunk_document
from app.rag.embeddings import EmbeddingModel
from app.utils.helpers import (
    get_pdf_files,
    ensure_directory,
    save_pickle,
    save_json,
    setup_logger,
)

import faiss
import numpy as np


logger = setup_logger(__name__)


def build_index():
    """
    Build the FAISS vector index from all PDFs.
    """

    ensure_directory(PROCESSED_DIR)

    pdf_files = get_pdf_files(PAPERS_DIR)

    if not pdf_files:
        logger.error("No PDF files found.")
        return

    embedder = EmbeddingModel()

    all_chunks = []
    metadata = []

    logger.info(f"Found {len(pdf_files)} PDF files.")

    # -------------------------
    # Process each PDF
    # -------------------------

    for pdf_path in pdf_files:

        logger.info(f"Processing {pdf_path.name}")

        pages = load_pdf(pdf_path)

        chunks = chunk_document(
            pages=pages,
            paper_name=pdf_path.stem,
        )

        all_chunks.extend(chunks)

    logger.info(f"Generated {len(all_chunks)} chunks.")

    # -------------------------
    # Generate embeddings
    # -------------------------

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = embedder.embed_documents(texts)

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    # -------------------------
    # Metadata
    # -------------------------

    metadata = [
        {
            "paper": chunk["paper"],
            "page": chunk["page"],
            "text": chunk["text"],
        }
        for chunk in all_chunks
    ]

    # -------------------------
    # Save everything
    # -------------------------

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    save_pickle(metadata, METADATA_PATH)

    save_json(metadata, CHUNKS_PATH)

    logger.info("Index saved successfully.")

    logger.info(f"Vectors : {index.ntotal}")

    logger.info(f"Saved to : {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    build_index()