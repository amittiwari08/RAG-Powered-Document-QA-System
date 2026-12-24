import pytest
from streamlit.testing.v1 import AppTest

from app.generation import llm_chain
from tests.conftest import FakeLLM


@pytest.fixture
def start(fake_models, monkeypatch):
    def _start(*replies):
        llm = FakeLLM(*replies)
        monkeypatch.setattr(llm_chain, "available_models", lambda key="": {"fake": llm})
        app = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
        assert not app.exception
        return app, llm

    return _start


def upload(app, *files):
    app.file_uploader[0].set_value([(name, data, "text/plain") for name, data in files])
    submit = next(b for b in app.button if b.label == "Add to library")
    submit.click().run()
    assert not app.exception


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def test_upload_ask_follow_up_and_remove(start):
    app, llm = start("It costs $5 to $10 [1].", "refund time", "Ten days [1].")
    assert app.chat_input[0].disabled
    upload(app, ("fees.txt", b"The fee is $5 to $10. Refunds take ten days."))

    app.chat_input[0].set_value("What is the fee?").run()
    assert not app.exception
    assert "\\$5 to \\$10" in app.chat_message[1].markdown[0].value
    assert app.session_state.messages[1]["content"].startswith("It costs $5")

    assert ":yellow-background[**1**]" in app.chat_message[1].markdown[0].value

    app.chat_input[0].set_value("And refunds?").run()
    assert len(app.chat_message) == 4
    assert "Searched for: refund time" in app.chat_message[3].caption[0].value

    click(app, "Remove")
    assert app.session_state.library == {}
    assert len(app.session_state["index"]) == 0


def test_duplicate_and_bad_files_are_reported(start):
    app, _ = start()
    upload(app, ("a.txt", b"hello there"), ("copy.txt", b"hello there"), ("b.txt", b""))
    assert len(app.session_state.library) == 1
    assert "already in your library" in app.info[0].value
    assert "empty" in app.warning[0].value


def test_summary(start):
    app, llm = start("A short note.")
    upload(app, ("a.txt", b"hello there"))
    click(app, "Summarize")
    assert app.session_state.messages[1]["content"].startswith("A short note.")
    assert "hello there" in llm.calls[0][-1]["content"]


def test_model_failure_is_shown_and_not_saved(start):
    app, _ = start(RuntimeError("secret detail"))
    upload(app, ("a.txt", b"hello there"))
    app.chat_input[0].set_value("Hi?").run()
    assert "failed to answer" in app.error[0].value
    assert "secret" not in app.error[0].value
    assert app.session_state.messages == []


def test_sessions_do_not_share_documents(start):
    first, _ = start()
    upload(first, ("private.txt", b"my salary"))
    second, _ = start()
    assert second.session_state.library == {}
    assert len(second.session_state["index"]) == 0


def test_only_real_citations_are_highlighted(start):
    app, _ = start("Ten days [1], not [7]. Use `row[1]` or [1](https://example.com).")
    upload(app, ("fees.txt", b"Refunds take ten days."))
    app.chat_input[0].set_value("When?").run()
    shown = app.chat_message[1].markdown[0].value
    assert shown.count(":yellow-background[") == 1
    assert "[7]" in shown and "`row[1]`" in shown and "[1](https://example.com)" in shown


def test_file_names_are_not_read_as_html(start):
    app, _ = start()
    upload(app, ("<img src=x>.txt", b"hello"))
    cards = [e.proto.body for e in app.sidebar.get("html") if 'class="file"' in e.proto.body]
    assert len(cards) == 1
    assert "<img" not in cards[0] and "&lt;img" in cards[0]


def test_key_box_moves_to_the_sidebar_and_keeps_the_key(fake_models, monkeypatch):
    models = lambda key="": {"fake": FakeLLM()} if key else {}  # noqa: E731
    monkeypatch.setattr(llm_chain, "available_models", models)
    app = AppTest.from_file("../streamlit_app.py", default_timeout=30).run()
    assert not app.sidebar.text_input
    app.text_input[0].set_value("gsk_test").run()
    assert not app.exception
    assert app.sidebar.text_input[0].value == "gsk_test"


def test_starter_question_is_asked(start):
    app, llm = start("Ten days [1].")
    upload(app, ("fees.txt", b"Refunds take ten days."))
    click(app, "What are the main points?")
    assert app.session_state.messages[0]["content"] == "What are the main points?"
    assert "What are the main points?" not in [b.label for b in app.button]
