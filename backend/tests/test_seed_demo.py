"""
scripts/seed_demo.py: the demo cohort is built by the real /conversation/extract
path from stored transcripts. Replay mode returns committed raw Gemini
responses only when model, temperature and prompt hash match the recording.
No network: these tests replay the committed synthetic_v2 run-1 recordings.

Run with:
    cd backend && python3 -m pytest tests/test_seed_demo.py -q
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as main_module
from app.database import Base, StudentDB
from scripts import seed_demo

BACKEND = Path(__file__).resolve().parents[1]
RUN1 = BACKEND / "eval" / "results" / "extraction_eval_synthetic" / "runs" / "prod_t0.1" / "run1"


def seed(db, recordings=RUN1, *extra):
    return seed_demo.main(["--db", str(db), "--set", "synthetic_v2", "--recordings", str(recordings), *extra])


def test_replay_reproduces_the_recorded_extraction(tmp_path):
    db = tmp_path / "demo.db"
    assert seed(db) == 0
    c = sqlite3.connect(db)
    assert c.execute("select count(*) from students").fetchone()[0] == 20
    assert c.execute("select count(*) from familiarity").fetchone()[0] == 0
    assert c.execute("select count(*) from responses where scenario_id='conversational_interview'").fetchone()[0] == 20
    assert c.execute("select count(*) from assessments where status='complete'").fetchone()[0] == 20
    for rec_path in sorted(RUN1.glob("p*.json")):
        rec = json.loads(rec_path.read_text())
        rows = c.execute(
            "select trait, rubric_indicator, polarity, strength, span, decision from evidence_units "
            "where session_id = ?", (f"demo-synthetic_v2-{rec['transcript_id']}",)).fetchall()
        mine = sorted(
            [dict(zip(["dimension", "indicator", "polarity", "strength", "quote", "decision"], r)) for r in rows],
            key=lambda d: json.dumps(d, sort_keys=True))
        assert mine == rec["endpoint_stored_decisions"], rec["transcript_id"]


def test_replay_refuses_a_recording_for_a_different_prompt(tmp_path):
    recs = tmp_path / "recs"
    shutil.copytree(RUN1, recs)
    tampered = json.loads((recs / "p03.json").read_text())
    tampered["prompt_hash"] = "0" * 64
    (recs / "p03.json").write_text(json.dumps(tampered))

    db = tmp_path / "demo.db"
    assert seed(db, recs) == 1
    c = sqlite3.connect(db)
    assert c.execute("select count(*) from students").fetchone()[0] == 19
    err = c.execute("select params_json from extraction_runs where session_id='demo-synthetic_v2-p03'").fetchone()[0]
    assert "prompt sha256 differs" in err


def test_refuses_the_main_dev_db(tmp_path):
    with pytest.raises(SystemExit):
        seed(tmp_path / "behavioral_team_formation.db")


def test_existing_db_needs_rebuild(tmp_path):
    db = tmp_path / "demo.db"
    db.write_bytes(b"")
    with pytest.raises(SystemExit):
        seed(db)


def test_startup_skips_sample_familiarity_edges_for_students_not_on_the_roster(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = Session()
    db.add(StudentDB(id="s_demo_only", name="Demo Student"))
    db.commit()
    db.close()
    monkeypatch.setattr(main_module, "SessionLocal", Session)
    monkeypatch.setattr(main_module, "init_db", lambda: None)

    with TestClient(main_module.app):
        pass

    with engine.connect() as conn:
        assert conn.exec_driver_sql("select count(*) from familiarity").scalar() == 0
        assert conn.exec_driver_sql("select count(*) from students").scalar() == 1
