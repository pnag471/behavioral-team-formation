"""
GET /teams/{id}/explanation is a deterministic template (app/team_evidence.py):
no model call, byte-identical on every load, built from the floor status, the
trait mix and members' stored accepted quotes.

Run with:
    cd backend && python3 -m pytest tests/test_deterministic_explanation.py -q
"""
from __future__ import annotations

import re

from fastapi.testclient import TestClient

from app import team_evidence as te
from app.database import EvidenceUnitDB
from app.main import app
from app.models import CollaborationSignature, Student


def stu(sid, accountability="high", cooperativeness="high", unknown=()):
    return Student(id=sid, name=sid.upper(),
                   collaboration_signature=CollaborationSignature(
                       accountability=accountability, cooperativeness=cooperativeness),
                   under_determined_dims=list(unknown))


def status(students, dim="accountability", policy="one_low_per_team"):
    return {f["dimension"]: f for f in te.floor_status(students, policy)}[dim]


# ---------------------------------------------------------------------------
# Floor status
# ---------------------------------------------------------------------------

def test_floor_holds_when_unknowns_cannot_break_it():
    f = status([stu("a"), stu("b", "low"), stu("c")])
    assert f["status"] == te.FLOOR_HOLDS and f["low_members"] == ["B"]
    assert status([stu("a"), stu("b"), stu("c", unknown=["accountability"])])["status"] == te.FLOOR_HOLDS


def test_floor_holds_vacuously_when_unknowns_could_break_it():
    f = status([stu("a", "low"), stu("b", unknown=["accountability"]), stu("c")])
    assert f["status"] == te.FLOOR_HOLDS_VACUOUSLY
    assert f["unknown_members"] == ["B"]
    assert "holds only because that level is unknown" in f["summary"]


def test_floor_unknown_when_no_member_has_evidence():
    f = status([stu(x, unknown=["accountability"]) for x in "abc"])
    assert f["status"] == te.FLOOR_UNKNOWN and "cannot be checked" in f["summary"]


def test_floor_violated_and_zero_tolerance_limit():
    assert status([stu("a", "low"), stu("b", "low")])["status"] == te.FLOOR_VIOLATED
    assert status([stu("a", "low"), stu("b")], policy="zero_tolerance")["status"] == te.FLOOR_VIOLATED
    assert status([stu("a"), stu("b", unknown=["accountability"])], policy="zero_tolerance")["status"] \
        == te.FLOOR_HOLDS_VACUOUSLY


def test_unknown_label_is_reported_as_unknown_not_the_display_default():
    s = stu("a", unknown=["cooperativeness"])
    assert s.collaboration_signature.cooperativeness == "high"     # display value on the row
    assert te.student_label(s, "cooperativeness") == te.UNKNOWN


# ---------------------------------------------------------------------------
# End to end on the seeded demo DB
# ---------------------------------------------------------------------------

def _generate(c):
    # Team size 3 (7 teams): this cohort has 6 students at cooperativeness=low, so
    # teams of 4 (5 teams) cannot satisfy one_low_per_team and /generate returns 422.
    r = c.post("/teams/generate", json={"profile": "behavior_only", "team_size": 3,
                                        "weights": {"skill_coverage": 0, "behavioral_compat": 1,
                                                    "availability_overlap": 0, "shared_interests": 0}})
    assert r.status_code == 200, r.text
    return r.json()


def test_explanation_is_deterministic_cites_stored_quotes_and_uses_no_model(demo_db, no_model):
    c = TestClient(app)
    body = _generate(c)
    db = demo_db()
    accepted = {r.span for r in db.query(EvidenceUnitDB).filter(EvidenceUnitDB.decision == "accepted")}
    db.close()

    for team in body["teams"]:
        first = c.get(f"/teams/{team['id']}/explanation")
        assert first.status_code == 200, first.text
        for _ in range(3):
            assert c.get(f"/teams/{team['id']}/explanation").content == first.content   # byte-identical
        exp = first.json()
        assert exp["generated_by"] == "deterministic_template"
        assert exp["norms_note"].startswith("Suggestions only")
        assert {f["dimension"] for f in exp["floor"]} == {"accountability", "cooperativeness"}
        assert all(f["status"] in (te.FLOOR_HOLDS, te.FLOOR_HOLDS_VACUOUSLY, te.FLOOR_UNKNOWN) for f in exp["floor"])
        assert "behavior-only optimizer" in exp["explanation"]
        quotes = re.findall(r'"([^"]+)"', exp["explanation"])
        assert all(q in accepted for q in quotes), "every quoted span must be a stored accepted evidence quote"
        assert "no single quote determines" in exp["explanation"]
