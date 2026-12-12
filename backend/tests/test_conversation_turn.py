"""
POST /conversation/turn: the hard turn cap (MAX_INTERVIEW_HISTORY) is a safety
backstop that closes the interview BEFORE any LLM call.

Run with:
    cd backend && python3 -m pytest tests/test_conversation_turn.py -q
"""
from __future__ import annotations

import pytest
from types import SimpleNamespace

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.conversation as conversation
import app.database as db_module
from app.database import Base, ResponseDB
from app.main import app


@pytest.fixture
def client(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    original_session, original_init = db_module.SessionLocal, db_module.init_db
    db_module.SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db_module.init_db = lambda: None

    # Any Gemini use would fail the test: the cap must return before the LLM is touched.
    def _no_llm():
        raise AssertionError("the turn cap must return before any LLM call")
    monkeypatch.setattr(conversation, "_get_gemini_client", _no_llm)

    with TestClient(app) as c:
        c.db = db_module.SessionLocal   # the in-memory session factory, for assertions
        yield c

    db_module.SessionLocal, db_module.init_db = original_session, original_init
    Base.metadata.drop_all(engine)


def test_turn_cap_closes_interview_without_llm(client):
    history = [
        {"role": "interviewer" if i % 2 == 0 else "student", "content": f"turn {i}"}
        for i in range(conversation.MAX_INTERVIEW_HISTORY)
    ]
    resp = client.post("/conversation/turn", json={
        "session_id": "sess-cap", "student_name": "Jordan Lee",
        "message": "one more answer", "history": history,
    })
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["is_complete"] is True
    assert body["session_id"] == "sess-cap"


# ---------------------------------------------------------------------------
# The transcript is saved to `responses` the moment the interview completes,
# without waiting for /extract ("Generate My Profile").
# ---------------------------------------------------------------------------

def _transcript_rows(client, session_id):
    db = client.db()
    try:
        return db.query(ResponseDB).filter_by(assessment_id=session_id,
                                              scenario_id="conversational_interview").all()
    finally:
        db.close()


def _student_turns(response_text, name):
    return [c for c in response_text.split("\n\n") if c.startswith(f"{name}: ")]


def test_turn_cap_saves_full_transcript(client):
    # History as the frontend sends it: ends with the student's latest answer.
    history = [
        {"role": "interviewer" if i % 2 == 0 else "student", "content": f"turn {i}"}
        for i in range(conversation.MAX_INTERVIEW_HISTORY)
    ]
    resp = client.post("/conversation/turn", json={
        "session_id": "sess-save-cap", "student_name": "Jordan Lee",
        "message": history[-1]["content"], "history": history,
    })
    assert resp.status_code == 200 and resp.json()["is_complete"] is True

    [row] = _transcript_rows(client, "sess-save-cap")
    assert row.student_id == "pending_sess-save-cap"
    assert len(_student_turns(row.response_text, "Jordan Lee")) == conversation.MAX_INTERVIEW_HISTORY // 2
    assert row.response_text.startswith("Interviewer: turn 0\n\nJordan Lee: turn 1\n\n")
    assert row.response_text.endswith(f"Interviewer: {resp.json()['message']}\n\n")


class _FakeChat:
    def __init__(self, reply):
        self.reply = reply

    def send_message(self, message):
        usage = SimpleNamespace(prompt_token_count=0, candidates_token_count=0, total_token_count=0)
        return SimpleNamespace(text=self.reply, usage_metadata=usage)


HISTORY = [
    {"role": "interviewer", "content": "Tell me about a project."},
    {"role": "student", "content": "I built the backend."},
    {"role": "interviewer", "content": "Any times that don't work?"},
    {"role": "student", "content": "Friday evenings."},
]


def test_natural_completion_saves_transcript(client, monkeypatch):
    closing = "That's everything I needed — thanks for being open about all of this."
    monkeypatch.setitem(conversation._active_sessions, "sess-save-done", _FakeChat(closing))
    resp = client.post("/conversation/turn", json={
        "session_id": "sess-save-done", "student_name": "Jordan Lee",
        "message": "Friday evenings.", "history": HISTORY,
    })
    assert resp.json()["is_complete"] is True
    [row] = _transcript_rows(client, "sess-save-done")
    assert row.response_text == conversation.format_transcript(
        [conversation.ConversationTurn(**t) for t in HISTORY]
        + [conversation.ConversationTurn(role="interviewer", content=closing)], "Jordan Lee")
    assert len(_student_turns(row.response_text, "Jordan Lee")) == 2


def test_incomplete_turn_saves_nothing(client, monkeypatch):
    monkeypatch.setitem(conversation._active_sessions, "sess-save-mid", _FakeChat("What happened next?"))
    resp = client.post("/conversation/turn", json={
        "session_id": "sess-save-mid", "student_name": "Jordan Lee",
        "message": "I built the backend.", "history": HISTORY[:2],
    })
    assert resp.json()["is_complete"] is False
    assert _transcript_rows(client, "sess-save-mid") == []
