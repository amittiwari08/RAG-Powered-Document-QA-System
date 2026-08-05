import streamlit as st
from langchain_community.llms import LlamaCpp
from app.config import LLM_MODEL_PATH, LLM_N_CTX, LLM_N_THREADS, LLM_MAX_TOKENS, LLM_TEMPERATURE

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


@st.cache_resource(show_spinner="Loading local model into memory (first question only)...")
def load_llm():
    return LlamaCpp(
        model_path=LLM_MODEL_PATH,
        n_ctx=LLM_N_CTX,
        n_threads=LLM_N_THREADS,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        stop=["Question:", "\nQuestion"],
        streaming=True,
        verbose=False,
    )


def get_relevant_docs(retriever, question):
    """Runs retrieval only -- used so sources are available immediately, before generation starts."""
    return retriever.invoke(question)


def stream_answer(llm, docs, question):
    """
    Yields answer text piece by piece as the model generates it, instead of
    waiting for the full answer. Pass the result to st.write_stream().
    """
    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    for chunk in llm.stream(prompt):
        yield chunk if isinstance(chunk, str) else getattr(chunk, "content", str(chunk))
