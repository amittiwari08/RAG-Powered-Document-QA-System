import hashlib
import html
import logging
import re

import streamlit as st

from app.config import BASE_DIR, EMBEDDING_MODEL, RERANK_MODEL
from app.generation import llm_chain
from app.ingestion.document_loader import SUPPORTED_EXTENSIONS, LoadError, load_document
from app.processing.text_splitter import split_sections
from app.retrieval.vector_store import HybridIndex

log = logging.getLogger(__name__)

st.set_page_config(page_title="Document Q&A", page_icon=":material/ink_highlighter:", layout="wide")
st.html(BASE_DIR / "assets" / "style.css")

BRAND = '<div class="brand"><span></span>Document Q&amp;A</div>'
WELCOME = """
<div class="welcome"><h1>Ask your documents. See the proof.</h1>
<p>Add a file and ask about it in plain language. Every answer points to
<mark>the exact passage</mark> it came from.</p></div>
"""
SCENE = """
<div class="scene" aria-hidden="true">
<div class="page"><b>Returns policy</b><i></i><i style="width:88%"></i><i style="width:64%"></i>
<p><mark>Refunds are paid within ten working days of approval.</mark></p>
<i></i><i style="width:92%"></i><i style="width:75%"></i></div>
<div class="answer">You get the money back within ten working days. <mark>1</mark></div>
</div>
"""
AVATARS = {"user": None, "assistant": ":material/ink_highlighter:"}
STARTERS = [
    "What are the main points?",
    "Which dates and deadlines are mentioned?",
    "Which amounts of money are mentioned?",
]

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


def show_message(message: dict, position: int) -> None:
    kind = "question" if message["role"] == "user" else "answer"
    with (
        st.container(key=f"{kind}_{position}"),
        st.chat_message(message["role"], avatar=AVATARS[message["role"]]),
    ):
        text = mark_citations(money_safe(message["content"]), len(message.get("sources", [])))
        st.markdown(text)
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
    position = len(state.messages)
    show_message(question, position)
    with (
        st.container(key=f"answer_{position + 1}"),
        st.chat_message("assistant", avatar=AVATARS["assistant"]),
    ):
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


def upload_form() -> None:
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


def key_input() -> None:
    st.text_input(
        "Groq API key",
        key="groq_key",
        type="password",
        help="Optional if the app already has a model. Kept only for this browser session.",
    )


def file_card(doc: dict) -> str:
    name = html.escape(doc["name"])
    kind = html.escape(doc["name"].rsplit(".", 1)[-1].upper()[:4])
    size = f"{max(doc['size_kb'], 1):,.0f} KB, passages: {doc['passages']}"
    return (
        f'<div class="file"><span class="kind">{kind}</span><div class="text">'
        f'<div class="name" title="{name}">{name}</div><div class="size">{size}</div></div></div>'
    )


models = llm_chain.available_models(state.get("groq_key", "").strip())
llm = None
summary_request = None

with st.sidebar:
    st.html(BRAND)
    if state.library:
        st.header("Library")
        for doc_id, doc in list(state.library.items()):
            with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                st.html(file_card(doc))
                with st.popover("", icon=":material/more_vert:", help="Document options"):
                    if st.button(
                        "Summarize", key=f"summarize_{doc_id}", icon=":material/summarize:"
                    ):
                        summary_request = doc_id
                    if st.button("Remove", key=f"remove_{doc_id}", icon=":material/delete:"):
                        state.index.remove(doc_id)
                        del state.library[doc_id]
                        st.rerun()
        upload_form()

    if models:
        st.header("Model")
        llm = models[st.selectbox("Answer with", list(models))]
        key_input()

    if state.messages:
        st.header("Conversation")
        with st.container(horizontal=True):
            st.download_button(
                "Download",
                transcript,
                "conversation.md",
                icon=":material/download:",
                width="stretch",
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

if not state.library and not state.messages:
    left, right = st.columns([11, 9], gap="large", vertical_alignment="center")
    with left:
        st.html(WELCOME)
        upload_form()
    right.html(SCENE)
elif not state.library:
    upload_form()

if not models:
    with st.container(border=True):
        st.markdown(
            "**Connect a language model to get answers.** Paste a free key from "
            "[Groq](https://console.groq.com/keys), or see the README to run a model on "
            "your own machine."
        )
        key_input()

chosen: list[str] = []
if len(state.library) > 1:
    chosen = st.multiselect(
        "Search in",
        list(state.library),
        format_func=lambda doc_id: state.library[doc_id]["name"],
        placeholder="All documents",
    )

for position, past in enumerate(state.messages):
    show_message(past, position)

ready = bool(models and state.library)
starter = None
starters = st.empty()
if ready and not state.messages:
    with starters.container():
        st.header("What do you want to know?")
        for text in STARTERS:
            if st.button(text, icon=":material/arrow_forward:"):
                starter = text

question = st.chat_input("Ask a question about your documents", disabled=not ready) or starter
if question or summary_request:
    starters.empty()
if summary_request and llm:
    name = state.library[summary_request]["name"]
    reply(f"Summarize {escape(name)}", lambda: summarize(llm, summary_request))
elif summary_request:
    st.warning("Add a language model first.")
elif question and ready:
    reply(question, lambda: answer_question(llm, question, chosen))
