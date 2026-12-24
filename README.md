# 📖 Document Q&A: RAG chat over your own files

Ask questions in plain language and get answers from your own documents. Each answer cites the passages it came from, with the page, slide or row.

## Features

- **Many formats:** PDF, DOCX, ODT, PPTX, XLSX, CSV, HTML, Markdown, text, code files and images
- **OCR:** scanned PDFs and photos of documents are read on your machine
- **Hybrid search:** meaning (embeddings with FAISS) and exact words (BM25) are searched together
- **Reranking:** a cross-encoder puts the best passages first
- **Cited answers:** answers carry `[1]`-style citations, and the full passages are shown below them
- **Follow-up questions:** "And in 2024?" is turned into a full question before the search
- **Summaries and filters:** summarize one document, or search only the ones you pick
- **Your choice of model:** Groq, any OpenAI-compatible server (Ollama, OpenAI and others), or a local GGUF model
- **Private sessions:** documents stay in memory for one browser session, and other visitors can't see them

## How it works

```
Files ─▶ Loader / OCR ─▶ Splitter ─▶ Embeddings ─▶ FAISS + BM25 index
                                                          │
Question ─▶ Rewrite follow-ups ─▶ Hybrid search ──────────┘
                                       │
                                       ▼
                                   Reranker ─▶ Language model ─▶ Answer with citations
```

| Stage | Tool |
|---|---|
| Splitting | LangChain text splitters |
| Embeddings | `BAAI/bge-small-en-v1.5` through FastEmbed (ONNX, no PyTorch) |
| Search | FAISS and BM25, merged with reciprocal rank fusion |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` |
| OCR | RapidOCR |
| Language model | `gpt-oss-20b` on Groq by default, or a local or OpenAI-compatible model |
| UI | Streamlit |

## Run it

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first upload downloads the embedding model (about 70 MB), and the first question downloads the reranker (about 80 MB).

### Choose a language model

Pick one of these:

1. **Groq.** Get a free key at [console.groq.com/keys](https://console.groq.com/keys). Paste it in the sidebar, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add it there.
2. **Ollama or another OpenAI-compatible server.** Set `LLM_BASE_URL` and `LLM_MODEL` in `secrets.toml`.
3. **Fully local.** Run `pip install -r requirements-local.txt`. This compiles llama.cpp, so you need a C++ compiler and CMake. The model (`Qwen3.5-2B`, over 1 GB) downloads on first use, or beforehand with `python download_model.py`.

With a hosted model, your question, the recent conversation and the matching passages are sent to that service. With the local option, everything stays on your machine.

## Deploy

- **Streamlit Community Cloud:** choose `streamlit_app.py`, pick Python 3.12 in the advanced settings, and add `GROQ_API_KEY` to the app's secrets. Anyone who can open the app can then use your key's quota. Leave the key out if visitors should bring their own.
- **Hugging Face Spaces or any Docker host:** use the included `Dockerfile`. The app listens on port 7860. On Spaces, add `GROQ_API_KEY` as a secret. Spaces also needs a settings block at the top of the README with `sdk: docker` and `app_port: 7860`.

## Settings

Set these as environment variables or in `secrets.toml`:

| Name | Default | What it does |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any FastEmbed text model |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Any FastEmbed cross-encoder, or empty to turn it off |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1000`, `150` | Passage size, in characters |
| `TOP_K` | `5` | Passages given to the language model |
| `OCR_MAX_PAGES` | `30` | Scanned pages read per PDF |

The default search models are made for English. For Hindi and other languages, set `EMBEDDING_MODEL` to `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and `RERANK_MODEL` to `BAAI/bge-reranker-v2-m3-int8`. The included OCR model may not read Hindi.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use small stand-ins for the embedding and language models, so they run offline.

## Known limits

- Documents and chats are gone when the browser session ends.
- OCR takes a few seconds per page on a CPU and can misread figures.
- Old Office formats (`.doc`, `.xls`, `.ppt`) aren't supported. Save them in the newer format first.

## Project structure

```
streamlit_app.py                  Screen and conversation
app/config.py                     Settings
app/ingestion/document_loader.py  Reads files into sections
app/processing/text_splitter.py   Splits sections into passages
app/embeddings/embedder.py        Embedding and reranking models
app/retrieval/vector_store.py     Hybrid index
app/generation/llm_chain.py       Prompts and language models
tests/                            Automated tests
```

## 🧑‍💻 Author

Built by Sualiha as part of an ML/backend portfolio project.
