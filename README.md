<p align="center">
  <img src="docs/images/banner.svg" width="100%" alt="Document Q&A. Ask your files a question. See the exact passage behind the answer.">
</p>

<p align="center">
  <a href="https://github.com/amittiwari08/RAG-Powered-Document-QA-System/actions/workflows/tests.yml"><img src="https://github.com/amittiwari08/RAG-Powered-Document-QA-System/actions/workflows/tests.yml/badge.svg?branch=main" height="24" alt="Test status"></a>
  <img src="docs/images/icons/badge-python.svg" height="24" alt="Python 3.12 or newer">
  <img src="docs/images/icons/badge-streamlit.svg" height="24" alt="Streamlit UI">
  <img src="docs/images/icons/badge-search.svg" height="24" alt="FAISS and BM25 search">
  <img src="docs/images/icons/badge-local.svg" height="24" alt="Runs locally or on Groq">
</p>

<p align="center">
  <a href="#-see-it-work">See it work</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-deploy">Deploy</a> ·
  <a href="#-settings">Settings</a>
</p>

Upload your PDFs, Word files, slides, spreadsheets or scans, then ask about them in plain language. The app finds the passages that matter, has a language model answer from them, and shows you those passages so you can check the answer yourself.

This technique is called **retrieval-augmented generation (RAG)**. A language model on its own hasn't read your files and may guess. Here it is given the right passages first and told to answer only from them.

## 👀 See it work

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/app-dark.png">
  <img src="docs/images/app-light.png" width="100%" alt="The app answering a question about a returns policy, then a follow-up question, with numbered citations">
</picture>
</p>

The first screen has everything you need to start:

<img src="docs/images/welcome.png" width="100%" alt="The welcome screen, with an upload box next to a page that has one sentence marked in yellow">

Press a source under an answer to read the passage behind it:

<img src="docs/images/sources.png" width="100%" alt="An answer with a source open, showing the cited passage and the file it came from">

## ✨ Features

<table>
  <tr>
    <td width="33%" valign="top"><img src="docs/images/icons/formats.svg" width="44" alt=""><br><b>Many kinds of files</b><br>PDF, DOCX, ODT, PPTX, XLSX, CSV, HTML, Markdown, text, code and images.</td>
    <td width="33%" valign="top"><img src="docs/images/icons/ocr.svg" width="44" alt=""><br><b>Reads scans</b><br>OCR turns scanned PDFs and photos of documents into text, on the machine running the app.</td>
    <td width="33%" valign="top"><img src="docs/images/icons/search.svg" width="44" alt=""><br><b>Hybrid search</b><br>Looks for the same meaning and for the same words, so names and codes aren't missed.</td>
  </tr>
  <tr>
    <td valign="top"><img src="docs/images/icons/rerank.svg" width="44" alt=""><br><b>Reranking</b><br>A second model reads the question next to each passage and puts the best ones first.</td>
    <td valign="top"><img src="docs/images/icons/citations.svg" width="44" alt=""><br><b>Cited answers</b><br>Numbers like <code>[1]</code> point to the source, with its page, slide or row where the file has one.</td>
    <td valign="top"><img src="docs/images/icons/followups.svg" width="44" alt=""><br><b>Follow-up questions</b><br>"And who must sign?" becomes a full question before the search runs.</td>
  </tr>
  <tr>
    <td valign="top"><img src="docs/images/icons/summaries.svg" width="44" alt=""><br><b>Summaries and filters</b><br>Summarize one document, or search only the ones you pick.</td>
    <td valign="top"><img src="docs/images/icons/models.svg" width="44" alt=""><br><b>Your choice of model</b><br>Groq, Ollama, any OpenAI-compatible server, or a model on your own machine.</td>
    <td valign="top"><img src="docs/images/icons/private.svg" width="44" alt=""><br><b>Separate sessions</b><br>Documents stay in memory for one browser session. Other visitors can't see them.</td>
  </tr>
</table>

## 🧠 How it works

<img src="docs/images/how-it-works.svg" width="100%" alt="Adding a file: read, split, embed, index. Asking a question: rewrite, search twice, merge, rerank, write an answer with citations.">

**When you add a file**

1. **Read.** Each file type has its own reader. It keeps the page, slide, sheet or row that the text came from, because the citations need it later. A PDF page with almost no text is treated as a scan and goes through OCR.
2. **Split.** Long text is cut into passages of up to 1,000 characters. Neighbouring passages can overlap by up to 150 characters, so an idea that crosses a cut isn't lost.
3. **Embed.** A small model turns each passage into a list of numbers that stands for its meaning. Passages about similar things get similar numbers.
4. **Index.** The numbers go into a FAISS index and the words go into a BM25 index. Both live in memory.

**When you ask a question**

1. **Rewrite.** If there is an earlier conversation, the model turns your message into a question that makes sense on its own.
2. **Search twice.** FAISS finds passages with a similar *meaning*: "money back" can find "refund". BM25 finds passages with the same *words*, which works better for names, codes and numbers.
3. **Merge.** Reciprocal rank fusion joins the two lists. A passage that ranks well in both moves up, and the best 20 stay.
4. **Rerank.** A cross-encoder compares the question with each of those passages directly. This is slower but more accurate, so it only runs on the short list. The top 5 go on.
5. **Write.** The language model gets those passages with numbers on them. It is told to cite each claim, and to say so when the documents don't have the answer.

<details>
<summary><b>Tools behind each step</b></summary>
<br>

| Step | Tool |
|---|---|
| Read | pypdfium2, python-docx, odfpy, python-pptx, openpyxl |
| OCR | RapidOCR |
| Split | LangChain text splitters |
| Embed | `BAAI/bge-small-en-v1.5` through FastEmbed (ONNX, no PyTorch) |
| Search | FAISS and BM25, merged with reciprocal rank fusion |
| Rerank | `Xenova/ms-marco-MiniLM-L-6-v2` |
| Write | `gpt-oss-20b` on Groq by default, or a local or OpenAI-compatible model |
| Screen | Streamlit |

</details>

## 🚀 Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/amittiwari08/RAG-Powered-Document-QA-System.git
cd RAG-Powered-Document-QA-System

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then, in the app:

1. Paste a free [Groq key](https://console.groq.com/keys) on the first screen, or set up another model from the table below.
2. Upload one or more files and press **Add to library**.
3. Ask a question, or pick one of the suggested ones.

The first upload downloads the embedding model (about 70 MB), and the first question downloads the reranker (about 80 MB).

### 🔑 Choose a language model

| Option | Good for | Set it up |
|---|---|---|
| **Groq** | The quickest start | Paste a key in the app, or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add it there |
| **Ollama or another OpenAI-compatible server** | A model you already run or pay for | Set `LLM_BASE_URL` and `LLM_MODEL` in `secrets.toml`, plus `LLM_API_KEY` if the server needs one |
| **Fully local** | Private documents | Run `pip install -r requirements-local.txt` |

The fully local option compiles llama.cpp, so it needs a C++ compiler and CMake. Its model (`Qwen3.5-2B`, over 1 GB) downloads on first use, or beforehand with `python download_model.py`.

> [!NOTE]
> With a hosted model, your question, the recent conversation and the matching passages are sent to that service. When you ask for a summary, text from the document is sent too. With the fully local option, they stay on your machine.

## 🌍 Deploy

**Streamlit Community Cloud**

1. Choose `streamlit_app.py` as the main file, and Python 3.12 in the advanced settings.
2. Add `GROQ_API_KEY` to the app's secrets, or leave it out if visitors should bring their own key.

**Hugging Face Spaces or any Docker host**

```bash
docker build -t document-qa .
docker run -p 7860:7860 -e GROQ_API_KEY=your-key document-qa
```

Then open `http://localhost:7860`. On Spaces, add `GROQ_API_KEY` as a secret, and put a settings block at the top of this README with `sdk: docker` and `app_port: 7860`.

> [!WARNING]
> If you add your own key to a public app, anyone who can open the app uses your key's quota.

## 🔧 Settings

Set these as environment variables or in `secrets.toml`:

| Name | Default | What it does |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any FastEmbed text model |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Any FastEmbed cross-encoder, or empty to turn it off |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `1000`, `150` | Passage size and overlap, in characters |
| `CANDIDATES` | `20` | Passages given to the reranker |
| `TOP_K` | `5` | Passages given to the language model |
| `OCR_MAX_PAGES` | `30` | Scanned pages read per PDF |

<details>
<summary><b>Using Hindi or another language</b></summary>
<br>

The default search models are made for English. For other languages, set:

```toml
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
```

The included OCR model may not read Hindi.

</details>

## 🗂️ Project structure

```
streamlit_app.py                  Screen and conversation
download_model.py                 Fetches the local model ahead of time
app/
├── config.py                     Settings
├── ingestion/document_loader.py  Reads files into sections
├── processing/text_splitter.py   Splits sections into passages
├── embeddings/embedder.py        Embedding and reranking models
├── retrieval/vector_store.py     Hybrid index
└── generation/llm_chain.py       Prompts and language models
assets/style.css                  Look of the screen, on top of .streamlit/config.toml
docs/images/                      Pictures and icons for this page
tests/                            Automated tests
```

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use small stand-ins for the embedding and language models, so they don't download any models.

## 🚧 Known limits

- Documents and chats are gone when the browser session ends.
- A file can be up to 50 MB.
- OCR takes a few seconds per page on a CPU and can misread figures.
- Old Office formats (`.doc`, `.xls`, `.ppt`) aren't supported. Save them in the newer format first.
- A language model can still make mistakes, so check the sources before you rely on an answer.

## 🧑‍💻 Author

Built by Sualiha as part of an ML/backend portfolio project.

<sub>Icons by <a href="https://lucide.dev">Lucide</a> (ISC licence). Fonts: Fraunces and Manrope (SIL Open Font License).</sub>
