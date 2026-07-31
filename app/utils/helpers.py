from pathlib import Path
from typing import List
import pickle
import json
import logging


def setup_logger(name: str) -> logging.Logger:
    """
    Create and return a configured logger.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler()

        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s - %(message)s"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def ensure_directory(path: Path) -> None:
    """
    Create a directory if it does not already exist.
    """
    path.mkdir(parents=True, exist_ok=True)


def save_pickle(data, filepath: Path) -> None:
    """
    Save an object to a pickle file.
    """
    with open(filepath, "wb") as f:
        pickle.dump(data, f)


def load_pickle(filepath: Path):
    """
    Load an object from a pickle file.
    """
    with open(filepath, "rb") as f:
        return pickle.load(f)


def save_json(data, filepath: Path) -> None:
    """
    Save data as formatted JSON.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_json(filepath: Path):
    """
    Load JSON data.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def get_pdf_files(directory: Path) -> List[Path]:
    """
    Return all PDF files in a directory sorted alphabetically.
    """
    return sorted(directory.glob("*.pdf"))


def clean_text(text: str) -> str:
    """
    Perform basic text cleaning.
    """
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")

    while "  " in text:
        text = text.replace("  ", " ")

    return text.strip()