"""
Behavioral team formation is deterministic and independent of input order,
both for form_teams() directly and through POST /teams/generate (DB rows
inserted in different orders). No LLM is involved in formation.

Run with:
    cd backend && python3 -m pytest tests/test_formation_determinism.py -q
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.database as db_module
from app.database import Base, StudentDB
from app.main import app
from app.matching import form_teams
from app.models import Student, TeamGenerationRequest

SEED = Path(__file__).resolve().parents[1] / "sample_students.json"
STUDENTS = [Student(**raw) for raw in json.loads(SEED.read_text())]


def partition(groups) -> frozenset:
    """Teams as a set of sets of student IDs: team order and member order don't matter."""
    return frozenset(frozenset(s.id for s in g) for g in groups)


def run(students):
    groups, _ = form_teams(students, TeamGenerationRequest(), [], [])
    return partition(groups)


def test_repeated_runs_are_identical():
    first = run(STUDENTS)
    assert all(run(STUDENTS) == first for _ in range(20))


def test_shuffled_input_orders_give_identical_teams():
    expected = run(STUDENTS)
    rng = random.Random(7)
    for _ in range(20):
        shuffled = STUDENTS[:]
        rng.shuffle(shuffled)
        assert run(shuffled) == expected


@pytest.fixture
def client_with_rows():
    """Returns a function that loads the seed students into a fresh in-memory DB
    in the given order and returns a TestClient."""
    engines = []

    def _make(order):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        engines.append(engine)
        Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        db = Session()
        for s in order:
            db.add(StudentDB(
                id=s.id, name=s.name,
                competence_signature=s.competence_signature.model_dump(),
                work_rhythm_signature=s.work_rhythm_signature.model_dump(),
                collaboration_signature=s.collaboration_signature.model_dump(),
                motivation_layer=s.motivation_layer.model_dump(),
                confidence_layer=s.confidence_layer.model_dump(),
            ))
        db.commit()
        db.close()
        db_module.SessionLocal = Session
        return TestClient(app)

    original_session, original_init = db_module.SessionLocal, db_module.init_db
    db_module.init_db = lambda: None
    yield _make
    db_module.SessionLocal, db_module.init_db = original_session, original_init
    for e in engines:
        Base.metadata.drop_all(e)


def test_generate_endpoint_is_independent_of_db_insertion_order(client_with_rows):
    results = []
    for seed in (1, 2, 3):
        order = STUDENTS[:]
        random.Random(seed).shuffle(order)
        with client_with_rows(order) as c:
            body = c.post("/teams/generate", json={"formation_mode": "behavioral"}).json()
        results.append(frozenset(frozenset(m["student_id"] for m in t["members"]) for t in body["teams"]))
    assert results[0] == results[1] == results[2]
    assert results[0] == run(STUDENTS)
