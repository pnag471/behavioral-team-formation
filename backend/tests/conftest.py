"""Shared fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND = Path(__file__).resolve().parents[1]
V2_RUN1 = BACKEND / "eval" / "results" / "extraction_eval_synthetic" / "runs" / "prod_t0.1" / "run1"


@pytest.fixture(scope="session")
def demo_db_path(tmp_path_factory):
    """A demo DB seeded once per test session by replaying the committed
    synthetic_v2 run-1 extraction recordings through the real /extract path
    (offline: no network, no API key)."""
    from scripts import seed_demo
    path = tmp_path_factory.mktemp("demo") / "demo.db"
    assert seed_demo.main(["--db", str(path), "--set", "synthetic_v2", "--recordings", str(V2_RUN1)]) == 0
    return path


@pytest.fixture
def demo_db(demo_db_path, monkeypatch):
    """Points every route at the seeded demo DB for one test; returns its session factory."""
    import app.database as db_module
    engine = create_engine(f"sqlite:///{demo_db_path}", connect_args={"check_same_thread": False})
    Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(db_module, "SessionLocal", Session)
    monkeypatch.setattr(db_module, "init_db", lambda: None)
    yield Session
    engine.dispose()


@pytest.fixture
def no_model(monkeypatch):
    """Any attempt to create or use a Gemini client fails the test."""
    import app.conversation as conversation
    import google.genai as genai

    def _forbidden(*a, **k):
        raise AssertionError("a model client was requested after extraction")
    monkeypatch.setattr(conversation, "_get_gemini_client", _forbidden)
    monkeypatch.setattr(genai, "Client", _forbidden)
