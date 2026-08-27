"""tests/unit/test_history.py — Unit tests for ChatHistory (SQLite)."""
import os
import tempfile
import pytest
from ragguard.rag.history import ChatHistory


@pytest.fixture
def history():
    """Fresh in-memory-style SQLite for each test."""
    tmp = tempfile.mktemp(suffix=".db")
    h = ChatHistory(db_path=tmp)
    yield h
    os.unlink(tmp)


def test_create_session_and_exists(history):
    history.create_session("abc123", "Test Session")
    assert history.session_exists("abc123")


def test_session_not_exists(history):
    assert not history.session_exists("does_not_exist")


def test_list_sessions_empty(history):
    assert history.list_sessions() == []


def test_list_sessions_returns_session(history):
    history.create_session("s1", "Session One")
    sessions = history.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["id"] == "s1"
    assert sessions[0]["name"] == "Session One"


def test_add_and_get_message(history):
    history.create_session("s1", "Test")
    history.add_message("s1", "user", "Hello!")
    history.add_message("s1", "assistant", "Hi there!")
    msgs = history.get_history("s1")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "Hello!"
    assert msgs[1]["role"] == "assistant"


def test_add_message_with_sources(history):
    history.create_session("s1", "Test")
    sources = [{"text": "chunk text", "score": 0.1, "doc_name": "doc.txt"}]
    history.add_message("s1", "assistant", "Answer", sources=sources)
    msgs = history.get_history("s1")
    assert msgs[0]["sources"] == sources


def test_delete_session(history):
    history.create_session("s1", "Test")
    history.add_message("s1", "user", "Q")
    history.delete_session("s1")
    assert not history.session_exists("s1")
    assert history.get_history("s1") == []


def test_update_doc_count(history):
    history.create_session("s1", "Test")
    history.update_doc_count("s1", 42)
    sessions = history.list_sessions()
    assert sessions[0]["doc_count"] == 42


def test_message_count_in_list(history):
    history.create_session("s1", "Test")
    history.add_message("s1", "user", "Q1")
    history.add_message("s1", "assistant", "A1")
    sessions = history.list_sessions()
    assert sessions[0]["message_count"] == 2
