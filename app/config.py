import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Vector store
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "..", "data", "faiss_index")

# LLM — fully offline: Llama-3.2-3B-Instruct (GGUF, 4-bit quantized)
LLM_REPO_ID = "bartowski/Llama-3.2-1B-Instruct-GGUF"
LLM_SOURCE_FILENAME = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
LLM_MODEL_PATH = os.path.join(BASE_DIR, "..", "models", LLM_SOURCE_FILENAME)
LLM_N_CTX = 4096
LLM_N_THREADS = 4
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.2

# Retrieval
TOP_K = 4
