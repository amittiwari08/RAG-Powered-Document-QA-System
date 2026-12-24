import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import openai
import pytest
from langchain_core.documents import Document

from app.generation import llm_chain
from tests.conftest import FakeLLM

PASSAGE = Document(
    page_content="Refunds take ten days", metadata={"source": "policy.pdf", "location": "page 3"}
)


def test_answer_prompt_has_numbered_sources_and_clean_history():
    llm = FakeLLM("Ten days [1].")
    history = [{"role": "assistant", "content": "Earlier answer [4]."}]
    assert "".join(llm_chain.stream_answer(llm, "How long?", [PASSAGE], history)).strip()
    messages = llm.calls[0]
    assert "[1] policy.pdf, page 3\nRefunds take ten days" in messages[-1]["content"]
    assert "[4]" not in messages[1]["content"]


def test_only_follow_ups_are_rewritten():
    llm = FakeLLM('"refund time for 2024"')
    assert llm_chain.standalone_question(llm, "How long?", []) == "How long?"
    assert llm.calls == []
    history = [{"role": "user", "content": "How long do refunds take?"}]
    assert llm_chain.standalone_question(llm, "And in 2024?", history) == "refund time for 2024"


def test_cited_numbers_ignores_made_up_sources():
    assert llm_chain.cited_numbers("A [2][1]. B [2, 3]. C [9].", 3) == [2, 1, 3]


def test_long_documents_are_sampled_to_the_end():
    passages = [Document(page_content=f"part{i}.") for i in range(100)]
    text, complete = llm_chain.summary_excerpt(passages)
    assert not complete
    assert "part0." in text and "part91." in text
    assert llm_chain.summary_excerpt(passages[:3]) == ("part0.\n\npart1.\n\npart2.", True)


@pytest.fixture
def server():
    """A small stand-in for an OpenAI-compatible server."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if self.headers["Authorization"] == "Bearer bad":
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta in ({"role": "assistant"}, {"content": "Hel"}, {"content": "lo"}):
                chunk = {"id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m"}
                chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", requests
    httpd.shutdown()


def test_chat_server_streams_text(server):
    url, requests = server
    model = llm_chain.ChatServer(url, "", "m")
    assert list(model.stream([{"role": "user", "content": "hi"}])) == ["Hel", "lo"]
    assert requests[0]["stream"] is True


def test_rejected_key_is_explained(server):
    with pytest.raises(openai.AuthenticationError) as error:
        list(llm_chain.ChatServer(server[0], "bad", "m").stream([]))
    assert "key was rejected" in llm_chain.explain_error(error.value)


def test_models_depend_on_what_is_configured(monkeypatch):
    for name in ("GROQ_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm_chain.importlib.util, "find_spec", lambda name: None)
    assert llm_chain.available_models() == {}
    assert "gpt-oss-20b (Groq)" in llm_chain.available_models("key")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen")
    assert list(llm_chain.available_models()) == ["qwen"]
