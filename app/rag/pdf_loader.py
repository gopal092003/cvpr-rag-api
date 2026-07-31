from pathlib import Path

import fitz  # PyMuPDF

from app.utils.helpers import clean_text


def load_pdf(pdf_path: Path) -> list[dict]:
    """
    Extract text from a PDF page by page.

    Returns:
        [
            {
                "page": 1,
                "text": "..."
            },
            ...
        ]
    """

    pages = []

    document = fitz.open(pdf_path)

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text")

        text = clean_text(text)

        if not text:
            continue

        pages.append(
            {
                "page": page_number,
                "text": text,
            }
        )

    document.close()

    return pages