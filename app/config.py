"""Settings. Every value can be overridden with an environment variable.

Streamlit copies the top-level keys of .streamlit/secrets.toml into the
environment, so secrets set there work too.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Embeddings and reranking. For Hindi or other languages, use for example
# EMBEDDING_MODEL="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# RERANK_MODEL="BAAI/bge-reranker-v2-m3-int8"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")  # "" turns it off

# Chunking, in characters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval
CANDIDATES = int(os.getenv("CANDIDATES", "20"))  # passages passed to the reranker
TOP_K = int(os.getenv("TOP_K", "5"))  # passages passed to the language model

# OCR runs on the CPU at a few seconds per page, so long scans are capped
OCR_MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "30"))

# Generation
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
HISTORY_MESSAGES = 6
SUMMARY_CHARS = 12_000

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

# Local model, used when llama-cpp-python is installed
LOCAL_REPO_ID = os.getenv("LOCAL_REPO_ID", "unsloth/Qwen3.5-2B-GGUF")
LOCAL_FILENAME = os.getenv("LOCAL_FILENAME", "Qwen3.5-2B-Q4_K_M.gguf")
LOCAL_MODEL_DIR = BASE_DIR / "models"
LOCAL_N_CTX = int(os.getenv("LOCAL_N_CTX", "8192"))
LOCAL_N_THREADS = int(os.getenv("LOCAL_N_THREADS", str(os.cpu_count() or 4)))
