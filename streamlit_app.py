import streamlit as st
import tempfile, os, time

from app.config import LLM_MODEL_PATH
from app.ingestion.document_loader import load_document
from app.processing.text_splitter import split_text
from app.retrieval.vector_store import add_documents, remove_documents, load_vector_store, get_retriever
from app.generation.llm_chain import load_llm, get_relevant_docs, stream_answer

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📖", layout="wide")

if not os.path.exists(LLM_MODEL_PATH):
    st.error(
        "**Local model not found.**\n\n"
        "This app runs fully offline and needs the language model downloaded once before first use.\n\n"
        "Open a terminal in this project folder and run:\n\n"
        "```\npython download_model.py\n```\n\n"
        "This downloads a ~2 GB file one time. Once it finishes, refresh this page."
    )
    st.stop()

# ────────────────────────────────────────────────────────────────────────────
# THEME — "Dusk" palette: deep purple structure, warm sunset-orange glow
# ────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700;9..144,800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --paper: #FFF8F0;
    --ink: #2B0A3D;
    --ink-soft: #6B4C7A;
    --purple-deep: #3E0856;
    --purple-mid: #5C1980;
    --orange: #FAAE62;
    --orange-deep: #E8893A;
    --orange-pale: #FDEAD0;
    --purple-pale: #F1E4F7;
    --warm-border: #E9D9C3;
    --card-bg: #FFFFFF;
}

/* ---------- Base ---------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: var(--paper) !important;
    font-family: 'Manrope', sans-serif;
    color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"],
label, .stCaption, small {
    color: var(--ink) !important;
}
[data-testid="stCaptionContainer"] * { color: var(--ink-soft) !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background-color: #FBEEDD;
    border-right: 1px solid var(--warm-border);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: 'Fraunces', serif;
    color: var(--purple-deep) !important;
    font-weight: 700;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: var(--purple-mid) !important;
}

/* ---------- Hero header with dusk-sun motif ---------- */
.hero {
    padding: 36px 38px;
    background: linear-gradient(135deg, #3E0856 0%, #2A0540 100%);
    border-radius: 18px;
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
    border-bottom: 4px solid var(--orange);
}
.hero::before {
    content: "";
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(250,174,98,0.9) 0%, rgba(250,174,98,0.25) 45%, transparent 70%);
    filter: blur(2px);
}
.hero::after {
    content: "";
    position: absolute;
    bottom: -90px; right: 40px;
    width: 340px; height: 340px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(250,174,98,0.18) 0%, transparent 65%);
}
.hero .eyebrow {
    font-family: 'Manrope', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--orange);
    font-weight: 700;
    position: relative;
}
.hero .title {
    font-family: 'Fraunces', serif;
    font-optical-sizing: auto;
    font-weight: 800;
    font-size: 2.5rem;
    color: #FFFFFF;
    margin: 8px 0 8px 0;
    position: relative;
}
.hero .subtitle {
    font-family: 'Manrope', sans-serif;
    font-size: 0.98rem;
    color: rgba(255,255,255,0.85);
    max-width: 620px;
    position: relative;
}

/* ---------- Stat cards ---------- */
.stat-card {
    background: var(--card-bg);
    border: 1px solid var(--warm-border);
    border-radius: 14px;
    padding: 16px 18px;
    text-align: left;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 2px 8px rgba(62,8,86,0.05);
}
.stat-card .stat-badge {
    width: 42px; height: 42px;
    border-radius: 10px;
    background: var(--orange-pale);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem;
    flex-shrink: 0;
}
.stat-card .stat-value {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    font-size: 1.7rem;
    color: var(--purple-deep);
    line-height: 1.1;
}
.stat-card .stat-label {
    font-size: 0.76rem;
    color: var(--ink-soft) !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ---------- File uploader ---------- */
[data-testid="stFileUploader"] section {
    background-color: var(--card-bg) !important;
    border: 1.5px dashed var(--purple-mid) !important;
    border-radius: 12px;
}
[data-testid="stFileUploader"] section * { color: var(--ink) !important; }
[data-testid="stFileUploader"] button {
    background-color: var(--purple-deep) !important;
    color: #FFFFFF !important;
    border-radius: 6px !important;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background-color: var(--orange);
    color: var(--purple-deep) !important;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 0.55rem 1.1rem;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background-color: var(--orange-deep);
    color: #FFFFFF !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(62,8,86,0.25);
}
.stButton > button p { color: inherit !important; }

/* ---------- Document library cards ---------- */
.doc-card {
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--card-bg);
    border: 1px solid var(--warm-border);
    border-left: 3px solid var(--purple-mid);
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 0.88rem;
}
.doc-card .doc-icon { font-size: 1.2rem; }
.doc-card .doc-name { font-weight: 700; color: var(--ink) !important; }
.doc-card .doc-meta { font-size: 0.76rem; color: var(--ink-soft) !important; }

/* ---------- Chat bubbles, color-coded by role ---------- */
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
[data-testid="stChatMessage"] {
    background-color: var(--card-bg);
    border: 1px solid var(--warm-border);
    border-radius: 12px;
    padding: 6px 10px;
    margin-bottom: 10px;
    animation: fadeSlideIn 0.3s ease-out;
}
[data-testid="stChatMessage"] p { color: var(--ink) !important; }
[data-testid="stChatMessage"]:has(img[alt="🧑"]) {
    background-color: var(--orange-pale);
    border-color: #F3D6A6;
}
[data-testid="stChatMessage"]:has(img[alt="📖"]) {
    background-color: var(--purple-pale);
    border-color: #DCC3E8;
}

/* ---------- Chat input — explicit contrast fix (aggressive, covers all wrapper layers) ---------- */
[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"],
[data-testid="stChatInputContainer"] {
    background-color: var(--paper) !important;
}
[data-testid="stChatInput"],
div[class*="stChatInput"] {
    background-color: var(--card-bg) !important;
    border: 1.5px solid var(--purple-mid) !important;
    border-radius: 12px !important;
}
[data-testid="stChatInput"] textarea,
div[class*="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
    background-color: var(--card-bg) !important;
    color: var(--ink) !important;
    caret-color: var(--purple-deep) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
[data-testid="stChatInput"] textarea::placeholder,
div[class*="stChatInput"] textarea::placeholder {
    color: var(--ink-soft) !important;
    -webkit-text-fill-color: var(--ink-soft) !important;
    opacity: 0.75 !important;
}
[data-testid="stChatInput"] button svg { fill: var(--orange) !important; }

/* ---------- Source citation cards ---------- */
.source-card {
    background: var(--orange-pale);
    border-left: 4px solid var(--orange);
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 10px;
    font-size: 0.86rem;
    color: var(--ink) !important;
}
.source-card .source-label {
    font-family: 'Fraunces', serif;
    font-weight: 700;
    color: var(--purple-deep) !important;
    font-size: 0.84rem;
    margin-bottom: 4px;
    display: block;
}

/* ---------- Status pill ---------- */
.index-pill {
    display: inline-block;
    background-color: var(--purple-deep);
    color: var(--orange) !important;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
    margin-top: 6px;
}

/* ---------- Empty state ---------- */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--ink-soft) !important;
}
.empty-state .icon { font-size: 2.6rem; margin-bottom: 10px; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab"] {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    color: var(--ink-soft) !important;
}
.stTabs [aria-selected="true"] {
    color: var(--purple-deep) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--orange) !important;
}

/* ---------- Expander (source passages) ---------- */
[data-testid="stExpander"] summary {
    color: var(--purple-deep) !important;
    font-weight: 700;
}

hr { border-color: var(--warm-border) !important; }
</style>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ────────────────────────────────────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = load_vector_store()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_library" not in st.session_state:
    st.session_state.doc_library = []   # list of {"name":, "chunks":, "size_kb":}
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

EXT_ICONS = {
    "pdf": "📕", "docx": "📘", "odt": "📗", "txt": "📄", "md": "📝",
    "xlsx": "📊", "csv": "📊", "pptx": "📙",
    "py": "🐍", "java": "☕", "cpp": "⚙️", "c": "⚙️",
    "html": "🌐", "css": "🎨",
}

# ────────────────────────────────────────────────────────────────────────────
# HERO HEADER
# ────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="eyebrow">Retrieval-Augmented Generation</div>
    <div class="title">📖 Document Q&A</div>
    <div class="subtitle">Ask questions in plain language. Every answer is grounded in — and traceable to — the exact passages in your uploaded documents.</div>
</div>
""", unsafe_allow_html=True)

# Stat cards
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"""<div class="stat-card"><div class="stat-badge">📚</div><div>
    <div class="stat-value">{len(st.session_state.doc_library)}</div>
    <div class="stat-label">Documents Indexed</div></div></div>""", unsafe_allow_html=True)
with col2:
    st.markdown(f"""<div class="stat-card"><div class="stat-badge">🔎</div><div>
    <div class="stat-value">{st.session_state.total_chunks}</div>
    <div class="stat-label">Searchable Passages</div></div></div>""", unsafe_allow_html=True)
with col3:
    st.markdown(f"""<div class="stat-card"><div class="stat-badge">💬</div><div>
    <div class="stat-value">{len(st.session_state.chat_history)//2}</div>
    <div class="stat-label">Questions Asked</div></div></div>""", unsafe_allow_html=True)

st.write("")

# ────────────────────────────────────────────────────────────────────────────
# SIDEBAR — document tray + library
# ────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📥 Document Tray")
    st.caption("Upload source material for the assistant to read.")

    uploaded_files = st.file_uploader(
    "Upload a document",
    type=["pdf", "docx", "odt", "txt", "md", "xlsx", "csv", "pptx",
          "py", "java", "cpp", "c", "html", "css"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

    if uploaded_files and st.button("📚 Process Documents", use_container_width=True):
        all_chunks = []
        progress_bar = st.progress(0, text="Starting...")
        new_docs = []
        failed_files = []
        doc_bounds = []  # (start_index, end_index) into all_chunks, per new file

        for idx, file in enumerate(uploaded_files):
            progress_bar.progress(
                int((idx / len(uploaded_files)) * 60),
                text=f"Reading {file.name}...",
            )
            file_bytes = file.getvalue()

            if len(file_bytes) == 0:
                failed_files.append((file.name, "File is empty."))
                continue

            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.name}") as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                raw_text = load_document(tmp_path)
                doc_chunks = split_text(raw_text, source_name=file.name)
                start = len(all_chunks)
                all_chunks.extend(doc_chunks)
                doc_bounds.append((start, len(all_chunks)))
                new_docs.append({
                    "name": file.name,
                    "chunks": len(doc_chunks),
                    "size_kb": round(len(file_bytes) / 1024, 1),
                    "ext": file.name.lower().split(".")[-1],
                    "ids": [],  # filled in below once we know the FAISS ids
                })
            except ValueError as e:
                failed_files.append((file.name, str(e)))
            except Exception as e:
                failed_files.append((file.name, f"Unexpected error: {e}"))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        progress_bar.empty()

        if failed_files:
            for name, reason in failed_files:
                st.warning(f"⚠️ Skipped **{name}** — {reason}")

        if all_chunks:
            progress_bar = st.progress(75, text="Embedding chunks & merging into index...")
            # Merge into the EXISTING index instead of replacing it —
            # this is what fixes "only the last-processed doc is searchable".
            st.session_state.vector_store, new_ids = add_documents(
                st.session_state.vector_store, all_chunks
            )
            for doc, (start, end) in zip(new_docs, doc_bounds):
                doc["ids"] = new_ids[start:end]

            progress_bar.progress(100, text="Done!")
            time.sleep(0.4)
            progress_bar.empty()

            st.session_state.doc_library.extend(new_docs)
            st.session_state.total_chunks += len(all_chunks)

            st.markdown(
                f'<span class="index-pill">✓ Indexed {len(all_chunks)} passages from {len(new_docs)} file(s)</span>',
                unsafe_allow_html=True,
            )
            st.rerun()
        elif not failed_files:
            st.info("No content found to index.")

    st.markdown("---")

    if st.session_state.doc_library:
        st.markdown("### 📚 Library")
        for i, doc in enumerate(st.session_state.doc_library):
            icon = EXT_ICONS.get(doc["ext"], "📄")
            col_info, col_del = st.columns([5, 1])
            with col_info:
                st.markdown(f"""
                <div class="doc-card">
                    <span class="doc-icon">{icon}</span>
                    <div>
                        <div class="doc-name">{doc['name']}</div>
                        <div class="doc-meta">{doc['chunks']} passages · {doc['size_kb']} KB</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_del:
                if st.button("🗑️", key=f"remove_doc_{i}", help=f"Remove {doc['name']}"):
                    st.session_state.vector_store = remove_documents(
                        st.session_state.vector_store, doc["ids"]
                    )
                    st.session_state.total_chunks -= doc["chunks"]
                    st.session_state.doc_library.pop(i)
                    st.rerun()
        st.markdown("---")

    if st.session_state.chat_history and st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("💡 Answers are generated only from what you upload here — nothing is invented outside the source text.")

# ────────────────────────────────────────────────────────────────────────────
# MAIN — tabs: Chat / About
# ────────────────────────────────────────────────────────────────────────────
tab_chat, tab_about = st.tabs(["💬 Chat", "ℹ️ How it works"])

with tab_chat:
    if st.session_state.vector_store is None:
        st.markdown("""
        <div class="empty-state">
            <div class="icon">📄</div>
            <div><strong>No documents indexed yet</strong></div>
            <div>Upload a file in the sidebar and click <em>Process Documents</em> to begin.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            avatar = "📖" if msg["role"] == "assistant" else "🧑"
            with st.chat_message(msg["role"], avatar=avatar):
                st.write(msg["content"])

        query = st.chat_input("Ask a question about your documents...")
        if query:
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.chat_message("user", avatar="🧑"):
                st.write(query)

            with st.chat_message("assistant", avatar="📖"):
                retriever = get_retriever(st.session_state.vector_store)
                with st.spinner("Searching documents..."):
                    sources = get_relevant_docs(retriever, query)

                llm = load_llm()
                answer = st.write_stream(stream_answer(llm, sources, query))

                with st.expander(f"📎 View {len(sources)} source passage(s)"):
                    for i, doc in enumerate(sources):
                        st.markdown(f"""
                        <div class="source-card">
                            <span class="source-label">Source {i+1} — {doc.metadata.get('source')}</span>
                                {doc.page_content[:300]}...
                            </div>
                            """, unsafe_allow_html=True)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})

with tab_about:
    st.markdown("""
    #### How this works

    This tool uses **Retrieval-Augmented Generation (RAG)** — instead of relying purely on what a language model
    memorized during training, it searches your actual uploaded documents for the most relevant passages, then
    asks the model to answer using only that retrieved context.

    **Pipeline:**
    1. 📄 **Load** — your PDF/DOCX/TXT is parsed into raw text
    2. ✂️ **Chunk** — text is split into overlapping passages (~500 tokens each)
    3. 🧠 **Embed** — each passage is converted into a vector using `all-MiniLM-L6-v2`
    4. 🔍 **Retrieve** — FAISS finds the passages most semantically similar to your question
    5. 💬 **Generate** — a local Llama-3.2-3B-Instruct model (running entirely on your machine, no internet required) writes an answer grounded in those passages

    Every answer includes its source passages so you can verify the response yourself.
    """)
