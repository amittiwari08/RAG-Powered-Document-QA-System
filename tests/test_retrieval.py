import pytest
from langchain_core.documents import Document

from app.embeddings import embedder
from app.processing.text_splitter import split_sections
from app.retrieval.vector_store import HybridIndex, tokenize


def passage(text, doc_id="a"):
    return Document(page_content=text, metadata={"doc_id": doc_id, "source": doc_id})


@pytest.fixture
def index(fake_models):
    index = HybridIndex()
    index.add([passage("Refunds take ten days"), passage("Offices open at nine")])
    index.add([passage("Refunds need error code ZX-81", "b")])
    return index


def test_finds_passages_across_separate_uploads(index):
    assert "ZX-81" in index.search("what is ZX-81")[0].page_content
    assert "nine" in index.search("when do offices open")[0].page_content


def test_search_can_be_limited_to_one_document(index):
    found = index.search("refunds", doc_ids=["b"])
    assert [p.metadata["doc_id"] for p in found] == ["b"]


def test_removed_document_is_gone(index):
    index.remove("a")
    assert [p.metadata["doc_id"] for p in index.search("refunds offices")] == ["b"]
    index.remove("b")
    assert index.search("refunds") == []
    index.add([passage("Back again")])
    assert len(index.search("back")) == 1


def test_reranker_has_the_last_word(index, monkeypatch):
    monkeypatch.setattr(
        embedder, "rerank", lambda query, texts: [1.0 if "nine" in t else 0.0 for t in texts]
    )
    assert "nine" in index.search("refunds")[0].page_content


def test_hindi_words_stay_whole():
    assert tokenize("हिन्दी में") == ["हिन्दी", "में"]


def test_punctuation_only_text_is_accepted(fake_models):
    index = HybridIndex()
    index.add([passage("---")])
    assert len(index.search("???")) == 1


def test_full_stops_stay_with_their_sentence():
    section = Document(page_content="A short sentence. " * 200, metadata={})
    assert all(p.page_content.startswith("A") for p in split_sections([section]))


def test_split_passages_keep_their_location():
    section = Document(page_content="word " * 600, metadata={"source": "a", "location": "page 7"})
    passages = split_sections([section])
    assert len(passages) > 1
    assert all(p.metadata["location"] == "page 7" for p in passages)
