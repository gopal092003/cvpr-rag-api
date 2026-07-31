from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_document(
    pages: list[dict],
    paper_name: str,
) -> list[dict]:
    """
    Split a document into overlapping word chunks while preserving
    paper and page metadata.

    Args:
        pages: Output from pdf_loader.load_pdf()
        paper_name: Name of the paper (without extension)

    Returns:
        List of chunk dictionaries.
    """

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    if step <= 0:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    for page in pages:

        words = page["text"].split()

        for start in range(0, len(words), step):

            end = start + CHUNK_SIZE

            chunk_words = words[start:end]

            if not chunk_words:
                continue

            chunk_text = " ".join(chunk_words)

            chunks.append(
                {
                    "paper": paper_name,
                    "page": page["page"],
                    "text": chunk_text,
                }
            )

    return chunks