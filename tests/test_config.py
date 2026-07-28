from src import config


def test_locked_configuration():
    assert config.SUPPORTED_EXTENSIONS == {".pdf", ".docx", ".txt", ".csv"}
    assert (config.CHUNK_SIZE, config.CHUNK_OVERLAP) == (900, 150)
    assert config.RETRIEVAL_K == 5
    assert config.EMBEDDING_MODEL == "all-MiniLM-L6-v2"
    assert config.DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert config.FALLBACK_ANSWER == (
        "I don't know based on the uploaded materials."
    )
