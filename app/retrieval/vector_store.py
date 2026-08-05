import os
from langchain_community.vectorstores import FAISS
from app.embeddings.embedder import get_embedder
from app.config import FAISS_INDEX_PATH, TOP_K


def load_vector_store():
    if not os.path.exists(FAISS_INDEX_PATH):
        return None
    embedder = get_embedder()
    return FAISS.load_local(
        FAISS_INDEX_PATH, embedder, allow_dangerous_deserialization=True
    )


def add_documents(vector_store, documents):
    """
    Adds documents to the index. If no index exists yet, creates one.
    Returns (vector_store, ids) — ids are the chunk ids just added, so the
    caller can associate them with a specific source document for later removal.
    """
    embedder = get_embedder()
    if vector_store is None:
        vector_store = FAISS.from_documents(documents, embedder)
        ids = [vector_store.index_to_docstore_id[i] for i in range(len(documents))]
    else:
        ids = vector_store.add_documents(documents)
    vector_store.save_local(FAISS_INDEX_PATH)
    return vector_store, ids


def remove_documents(vector_store, ids):
    """Removes specific chunks (by id) from the index and persists the change."""
    if vector_store is None or not ids:
        return vector_store
    vector_store.delete(ids)
    vector_store.save_local(FAISS_INDEX_PATH)
    return vector_store


def get_retriever(vector_store):
    return vector_store.as_retriever(search_kwargs={"k": TOP_K})
