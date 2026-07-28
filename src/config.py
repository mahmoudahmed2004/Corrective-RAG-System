"""Locked project configuration values."""

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_ANSWER = "I don't know based on the uploaded materials."
