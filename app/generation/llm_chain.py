import os

import streamlit as st
from huggingface_hub import hf_hub_download
from langchain_community.llms import LlamaCpp

from app.config import (
    LLM_MODEL_PATH,
    LLM_REPO_ID,
    LLM_SOURCE_FILENAME,
    LLM_N_CTX,
    LLM_N_THREADS,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
)


PROMPT_TEMPLATE = """You are a careful research assistant. Answer the question using ONLY the context below.

Rules:

- Base your answer strictly on the provided context. Do not use outside knowledge.
- Be thorough and specific — include relevant names, numbers, and details from the context.
- If the context only partially answers the question, say what you found and note what's missing.
- If the answer is not in the context at all, say "I don't know" — never guess or make one up.
- Write in clear, complete sentences.

Context:
{context}

Question: {question}

Answer:"""


def ensure_model():
    """Download the GGUF model if it is not already available."""

    if os.path.exists(LLM_MODEL_PATH):
        return LLM_MODEL_PATH

    model_dir = os.path.dirname(LLM_MODEL_PATH)
    os.makedirs(model_dir, exist_ok=True)

    with st.spinner(
        "Downloading the language model for the first time. "
        "This may take a few minutes..."
    ):
        downloaded_path = hf_hub_download(
            repo_id=LLM_REPO_ID,
            filename=LLM_SOURCE_FILENAME,
            local_dir=model_dir,
        )

    return downloaded_path


@st.cache_resource(show_spinner="Loading local language model...")
def load_llm():
    """Download and load the local Llama model."""

    model_path = ensure_model()

    return LlamaCpp(
        model_path=model_path,
        n_ctx=LLM_N_CTX,
        n_threads=LLM_N_THREADS,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        stop=["Question:", "\nQuestion"],
        streaming=True,
        verbose=False,
    )


def get_relevant_docs(retriever, question):
    """Run document retrieval."""

    return retriever.invoke(question)


def stream_answer(llm, docs, question):
    """Generate a streaming answer from retrieved documents."""

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    prompt = PROMPT_TEMPLATE.format(
        context=context,
        question=question,
    )

    for chunk in llm.stream(prompt):
        yield (
            chunk
            if isinstance(chunk, str)
            else getattr(chunk, "content", str(chunk))
        )