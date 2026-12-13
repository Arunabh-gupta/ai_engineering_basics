import os


# Set safe dummy configuration before importing modules that create the client.
os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("BASE_URL", "https://example.test/v1")
os.environ.setdefault("EMBEDDINGS_BASE_URL", "https://example.test/v1")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("EMBEDDING_MODEL_NAME", "test-embedding-model")
os.environ.setdefault("TEMPERATURE", "0")
os.environ.setdefault("TOP_P", "1")
os.environ.setdefault("MAX_TOKENS", "100")
