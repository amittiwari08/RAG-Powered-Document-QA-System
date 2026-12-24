from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_sections(sections: list[Document]) -> list[Document]:
    """Split sections into passages. Each passage keeps its section's metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "। ", " ", ""],
        keep_separator="end",
    )
    return splitter.split_documents(sections)
