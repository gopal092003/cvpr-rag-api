from pathlib import Path
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# =========================
# Data Paths
# =========================

DATA_DIR = BASE_DIR / "data"

PAPERS_DIR = DATA_DIR / "papers"

PROCESSED_DIR = DATA_DIR / "processed"

FAISS_INDEX_PATH = PROCESSED_DIR / "index.faiss"

METADATA_PATH = PROCESSED_DIR / "metadata.pkl"

CHUNKS_PATH = PROCESSED_DIR / "chunks.json"

# =========================
# Embedding Configuration
# =========================

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

TOP_K = int(os.getenv("TOP_K", 3))

# =========================
# Groq Configuration
# =========================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

# =========================
# API Configuration
# =========================

API_TITLE = "CVPR 2019 Research Paper RAG API"

API_VERSION = "1.0.0"

# =========================
# Validation
# =========================

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Please add it to your .env file."
    )