import os


# ============================================================
# Base Directory
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# Embedding Model
# ============================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ============================================================
# Text Chunking
# ============================================================

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# ============================================================
# FAISS Vector Store
# ============================================================

FAISS_INDEX_PATH = os.path.join(
    BASE_DIR,
    "..",
    "data",
    "faiss_index",
)


# ============================================================
# Local LLM
# ============================================================
# Smaller model selected for cloud deployment.
# The model is downloaded automatically from Hugging Face.
#
# Model:
# Llama-3.2-1B-Instruct
#
# Quantization:
# Q4_K_M
# ============================================================

LLM_REPO_ID = "bartowski/Llama-3.2-1B-Instruct-GGUF"

LLM_SOURCE_FILENAME = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

LLM_MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    LLM_SOURCE_FILENAME,
)


# ============================================================
# LLM Configuration
# ============================================================

LLM_N_CTX = 4096
LLM_N_THREADS = 4
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.2


# ============================================================
# Retrieval Configuration
# ============================================================

TOP_K = 4