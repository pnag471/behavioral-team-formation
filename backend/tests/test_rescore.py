"""
POST /teams/rescore: with the model off, re-score every student from stored
evidence and re-run formation with the stored request; profiles and teams
must come back identical. Read-only.

Run with:
    cd backend && python3 -m pytest tests/test_rescore.py -q
"""
from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.database as db_module
from app.database import EvidenceUnitDB, FormationRunDB, TeamDB
from app.main import app

BEHAVIOR_ONLY = {"profile": "behavior_only", "team_size": 3}


def test_model_off_rescore_reproduces_profiles_and_teams(demo_db, no_model):
    c = TestClient(app)
    assert c.post("/teams/generate", json=BEHAVIOR_ONLY).status_code == 200
    db = demo_db()
    teams_before = [(t.id, t.members) for t in db.query(TeamDB).order_by(TeamDB.id)]
    runs_before = db.query(FormationRunDB).count()
    db.close()

    r = c.post("/teams/rescore")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_calls"] == 0
    assert body["students_total"] == body["students_rescored"] == 20
    assert body["profiles_identical"] == 20
    assert all(s["profile_identical"] and s["labels_identical"] for s in body["students"])
    assert body["teams_identical"] is True
    assert sorted(map(sorted, body["rescored_teams"])) == sorted(map(sorted, body["stored_teams"]))

    db = demo_db()   # read-only: nothing changed
    assert [(t.id, t.members) for t in db.query(TeamDB).order_by(TeamDB.id)] == teams_before
    assert db.query(FormationRunDB).count() == runs_before
    db.close()


@pytest.fixture
def scratch_copy(demo_db_path, tmp_path, monkeypatch):
    """A private copy of the demo DB that a test may modify."""
    path = tmp_path / "copy.db"
    shutil.copy(demo_db_path, path)
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(db_module, "SessionLocal", Session)
    monkeypatch.setattr(db_module, "init_db", lambda: None)
    yield Session
    engine.dispose()


def test_rescore_detects_a_changed_stored_quote(scratch_copy, no_model):
    c = TestClient(app)
    assert c.post("/teams/generate", json=BEHAVIOR_ONLY).status_code == 200
    db = scratch_copy()
    unit = (db.query(EvidenceUnitDB).filter(EvidenceUnitDB.decision == "accepted",
                                            EvidenceUnitDB.trait == "accountability")
            .order_by(EvidenceUnitDB.id).first())
    unit.span = "a sentence this student never said"   # no longer verbatim: rescore must reject it
    db.commit()
    session_id = unit.session_id
    db.close()

    body = c.post("/teams/rescore").json()
    changed = [s for s in body["students"] if not (s["profile_identical"] and s["labels_identical"])]
    assert len(changed) == 1 and body["profiles_identical"] == 19
    assert changed[0]["run_id"] is not None
    db = scratch_copy()
    assert db.query(EvidenceUnitDB).filter(EvidenceUnitDB.run_id == changed[0]["run_id"]).first().session_id == session_id
    db.close()


def test_rescore_needs_a_behavioral_formation_run(scratch_copy, no_model):
    c = TestClient(app)
    db = scratch_copy()
    db.query(FormationRunDB).delete()
    db.commit()
    db.close()
    assert c.post("/teams/rescore").status_code == 404

    assert c.post("/teams/generate", json={"formation_mode": "random", "team_size": 3}).status_code == 200
    r = c.post("/teams/rescore")
    assert r.status_code == 422 and "random" in r.json()["detail"]
