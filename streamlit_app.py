import hashlib
import logging
import re

import streamlit as st

from app.config import EMBEDDING_MODEL, RERANK_MODEL
from app.generation import llm_chain
from app.ingestion.document_loader import SUPPORTED_EXTENSIONS, LoadError, load_document
from app.processing.text_splitter import split_sections
from app.retrieval.vector_store import HybridIndex

log = logging.getLogger(__name__)

st.set_page_config(page_title="Document Q&A", page_icon="📖", layout="wide")
st.html("""
<style>
.hero {
    padding: 28px 34px; border-radius: 18px; border-bottom: 4px solid #FAAE62;
    background: radial-gradient(circle at 96% 0%, rgba(250,174,98,.85) 0, rgba(250,174,98,.2) 110px,
        transparent 190px), linear-gradient(135deg, #3E0856, #2A0540);
}
.hero h1 { color: #fff; font-family: Fraunces, serif; font-size: 2.2rem; margin: 0; padding: 0; }
.hero p { color: rgba(255,255,255,.88); margin: 6px 0 0; max-width: 620px; }
</style>
<div class="hero"><h1>Document Q&amp;A</h1>
<p>Ask questions in plain language and check every answer against its source.</p></div>
""")

state = st.session_state
state.setdefault("index", HybridIndex())
state.setdefault("library", {})  # doc_id -> {"name", "passages", "size_kb"}
state.setdefault("messages", [])
state.setdefault("notices", [])


def escape(text: str) -> str:
    """Show file names and the like as plain text inside Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>~$:])", r"\\\1", text)


def money_safe(text: str) -> str:
    """Stop Streamlit from reading "$5 to $10" as a formula."""
    return text.replace("$", "\\$")


def mark_citations(text: str, count: int) -> str:
    """Highlight citations such as [1] or [2, 3], but leave code and links alone."""

    def highlight(match: re.Match) -> str:
        numbers = [int(n) for n in match[1].split(",")]
        if not all(1 <= n <= count for n in numbers):
            return match[0]
        return " ".join(f":yellow-background[**{n}**]" for n in numbers)

    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.DOTALL)
    parts[::2] = [re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()", highlight, part) for part in parts[::2]]
    return "".join(parts)


def add_files(files) -> None:
    with st.status("Reading your documents...", expanded=True) as status:
        for file in files:
            data = file.getvalue()
            doc_id = hashlib.sha256(data).hexdigest()
            name = escape(file.name)
            if doc_id in state.library:
                state.notices.append(("info", f"**{name}** is already in your library."))
                continue
            st.write(f"Reading {name}")
            try:
                sections, warnings = load_document(file.name, data)
            except LoadError as error:
                log.warning("Could not read an upload", exc_info=True)
                state.notices.append(("warning", f"Skipped **{name}**. {error}"))
                continue
            passages = split_sections(sections)
            for passage in passages:
                passage.metadata["doc_id"] = doc_id
            st.write(f"Indexing {len(passages)} passages")
            try:
                state.index.add(passages)
            except Exception:
                log.exception("Indexing failed")
                state.notices.append(
                    ("error", f"Couldn't index **{name}**. See the app's log for details.")
                )
                continue
            state.library[doc_id] = {
                "name": file.name,
                "passages": len(passages),
                "size_kb": len(data) / 1024,
            }
            state.notices += [("info", f"**{name}**: {warning}") for warning in warnings]
        status.update(label="Done", state="complete")


def show_sources(message: dict) -> None:
    """One button per cited passage. The passages that weren't cited share the last one."""
    passages = message.get("sources")
    if not passages:
        return
    cited = llm_chain.cited_numbers(message["content"], len(passages))
    rest = [n for n in range(1, len(passages) + 1) if n not in cited]
    with st.container(horizontal=True, gap="small"):
        for n in cited:
            passage = passages[n - 1]
            title = escape(llm_chain.label(passage))
            with st.popover(f":yellow-background[**{n}**] {title}"):
                st.markdown(f"**{title}**")
                st.text(passage.page_content)
        if rest:
            with st.popover(f"{len(rest)} not cited" if cited else "Passages searched"):
                for n in rest:
                    st.markdown(f"**{n}. {escape(llm_chain.label(passages[n - 1]))}**")
                    st.text(passages[n - 1].page_content)


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(mark_citations(money_safe(message["content"]), len(message.get("sources", []))))
        if message.get("note"):
            st.caption(message["note"])
        show_sources(message)


def write_stream(stream) -> str:
    st.write_stream(money_safe(piece) for piece in stream_and_keep(stream))
    return "".join(state.pop("partial"))


def stream_and_keep(stream):
    state.partial = []
    for piece in stream:
        state.partial.append(piece)
        yield piece


def reply(user_text: str, produce) -> None:
    """Show the user's message, run `produce` for the answer, and save both."""
    question = {"role": "user", "content": user_text}
    show_message(question)
    with st.chat_message("assistant"):
        try:
            answer = produce()
        except Exception as error:
            log.exception("Answering failed")
            st.error(llm_chain.explain_error(error))
            return
        if not answer["content"].strip():
            st.error("The model returned an empty answer. Try again, or pick another model.")
            return
        if answer.get("note"):
            st.caption(answer["note"])
        show_sources(answer)
    state.messages += [question, answer]
    st.rerun()  # the sidebar was drawn before this answer existed


def answer_question(llm, question: str, doc_ids: list[str]) -> dict:
    history = [{"role": m["role"], "content": m["content"]} for m in state.messages]
    with st.spinner("Searching your documents..."):
        query = llm_chain.standalone_question(llm, question, history)
        passages = state.index.search(query, doc_ids)
    content = write_stream(llm_chain.stream_answer(llm, question, passages, history))
    note = f"Searched for: {escape(query)}" if query != question else ""
    return {"role": "assistant", "content": content, "sources": passages, "note": note}


def summarize(llm, doc_id: str) -> dict:
    passages = [p for p in state.index.passages if p.metadata["doc_id"] == doc_id]
    text, complete = llm_chain.summary_excerpt(passages)
    with st.spinner("Reading the document..."):
        stream = llm_chain.stream_summary(llm, state.library[doc_id]["name"], text)
        content = write_stream(stream)
    note = "" if complete else "This document is long, so the summary is based on a sample of it."
    return {"role": "assistant", "content": content, "note": note}


def transcript() -> str:
    parts = []
    for message in state.messages:
        who = "You" if message["role"] == "user" else "Assistant"
        parts.append(f"**{who}:** {message['content']}")
        sources = message.get("sources", [])
        cited = llm_chain.cited_numbers(message["content"], len(sources))
        parts += [f"- [{n}] {llm_chain.label(sources[n - 1])}" for n in cited]
    return "\n\n".join(parts)


summary_request = None

with st.sidebar:
    st.subheader("Documents")
    with st.form("upload", clear_on_submit=True, border=False):
        files = st.file_uploader(
            "Add documents", type=SUPPORTED_EXTENSIONS, accept_multiple_files=True
        )
        submitted = st.form_submit_button("Add to library", type="primary", width="stretch")
    if submitted and files:
        add_files(files)
        st.rerun()

    for kind, text in state.notices:
        getattr(st, kind)(text)
    state.notices = []

    for doc_id, doc in list(state.library.items()):
        info, menu = st.columns([5, 1], vertical_alignment="center")
        info.markdown(f"**{escape(doc['name'])}**")
        info.caption(f"Passages: {doc['passages']} · {max(doc['size_kb'], 1):,.0f} KB")
        with menu.popover("", icon=":material/more_vert:", help="Document options"):
            if st.button("Summarize", key=f"summarize_{doc_id}", icon=":material/summarize:"):
                summary_request = doc_id
            if st.button("Remove", key=f"remove_{doc_id}", icon=":material/delete:"):
                state.index.remove(doc_id)
                del state.library[doc_id]
                st.rerun()

    st.subheader("Model")
    groq_key = st.text_input(
        "Groq API key",
        type="password",
        help="Optional if the app already has a model. Kept only for this browser session.",
    )
    models = llm_chain.available_models(groq_key.strip())
    llm = models[st.selectbox("Answer with", list(models))] if models else None

    if state.messages:
        st.subheader("Conversation")
        st.download_button(
            "Download", transcript, "conversation.md", icon=":material/download:", width="stretch"
        )
        if st.button("Clear", icon=":material/delete_sweep:", width="stretch"):
            state.messages = []
            st.rerun()

    with st.expander("How it works"):
        st.markdown(
            f"""
1. **Read.** Text is taken from each file with its page, slide or row. Scans go through OCR.
2. **Search.** Meaning (`{EMBEDDING_MODEL}`) and exact words (BM25) are searched together.
3. **Rerank.** `{RERANK_MODEL or "off"}` puts the best passages first.
4. **Answer.** The model answers from those passages only, and cites them.

Documents stay in memory for this browser session only. With a hosted model such as
Groq, your question and the matching passages are sent to that service.
"""
        )

if not models:
    st.info(
        "Add a language model to get answers. Paste a free key from "
        "[Groq](https://console.groq.com/keys) in the sidebar, or see the README to run "
        "a model on your own machine."
    )
if not state.library:
    st.info("Add a document in the sidebar to begin.")

chosen: list[str] = []
if len(state.library) > 1:
    chosen = st.multiselect(
        "Search in",
        list(state.library),
        format_func=lambda doc_id: state.library[doc_id]["name"],
        placeholder="All documents",
    )

for past in state.messages:
    show_message(past)

ready = bool(models and state.library)
question = st.chat_input("Ask a question about your documents", disabled=not ready)
if summary_request and llm:
    name = state.library[summary_request]["name"]
    reply(f"Summarize {escape(name)}", lambda: summarize(llm, summary_request))
elif summary_request:
    st.warning("Add a language model first.")
elif question and ready:
    reply(question, lambda: answer_question(llm, question, chosen))
