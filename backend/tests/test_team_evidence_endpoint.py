"""
GET /teams/{id}/evidence: the floor each team satisfies and, per member, every
trait label with the accepted verbatim quotes behind it. Deterministic and
model-free. Also: the radar no longer draws unknown traits as if measured.

Run with:
    cd backend && python3 -m pytest tests/test_team_evidence_endpoint.py -q
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app import team_evidence as te
from app.database import EvidenceUnitDB, ExtractionRunDB, StudentDB
from app.main import app
from scoring.interview_adapter import normalize_text


def _teams(c):
    r = c.post("/teams/generate", json={"profile": "behavior_only", "team_size": 3})
    assert r.status_code == 200, r.text
    return r.json()["teams"]


def test_evidence_endpoint_traces_every_label_to_the_members_own_quotes(demo_db, no_model):
    c = TestClient(app)
    teams = _teams(c)
    db = demo_db()
    try:
        for team in teams:
            first = c.get(f"/teams/{team['id']}/evidence")
            assert first.status_code == 200, first.text
            assert c.get(f"/teams/{team['id']}/evidence").content == first.content
            body = first.json()
            assert body["generated_by"] == "deterministic_template"
            assert body["formation"]["profile"] == "behavior_only"
            assert [m["student_id"] for m in body["members"]] == [m["student_id"] for m in team["members"]]

            for member in body["members"]:
                assert member["evidence_available"] is True
                row = db.get(StudentDB, member["student_id"])
                run = db.get(ExtractionRunDB, member["run_id"])
                student_text = normalize_text(run.params_json["student_text"])
                accepted = {(u.trait, u.rubric_indicator, u.polarity, u.strength, u.span)
                            for u in db.query(EvidenceUnitDB).filter(EvidenceUnitDB.run_id == run.id,
                                                                     EvidenceUnitDB.decision == "accepted")}
                for trait in member["traits"]:
                    dim, label = trait["dimension"], trait["label"]
                    if dim in (row.under_determined_dims or []):
                        assert label == te.UNKNOWN and trait["evidence"] == []
                    else:
                        sig = row.collaboration_signature if dim in row.collaboration_signature else row.work_rhythm_signature
                        assert label == sig[dim]
                        assert trait["evidence"], f"{member['name']} {dim}={label} has no quote"
                    for q in trait["evidence"]:
                        assert (dim, q["indicator"], q["polarity"], q["strength"], q["quote"]) in accepted
                        assert normalize_text(q["quote"]) in student_text   # verbatim in this member's answers

            students = [s for s in (db.get(StudentDB, m["student_id"]) for m in team["members"])]
            expected_floor = te.floor_status(
                [te.Student(id=s.id, name=s.name, collaboration_signature=s.collaboration_signature,
                            work_rhythm_signature=s.work_rhythm_signature,
                            under_determined_dims=s.under_determined_dims or []) for s in students],
                "one_low_per_team")
            assert body["floor"] == expected_floor
            assert "no single quote is the reason" in body["note"]
    finally:
        db.close()


def test_radar_draws_unknown_traits_at_the_midpoint_and_flags_them(demo_db, no_model):
    c = TestClient(app)
    teams = _teams(c)
    db = demo_db()
    try:
        seen_unknown = False
        for team in teams:
            radar = c.get(f"/teams/{team['id']}/radar").json()
            axes = ["communication_style", "conflict_style", "leadership_style", "accountability", "planning_style"]
            for m in radar["members_radar"]:
                unknown = db.get(StudentDB, m["student_id"]).under_determined_dims or []
                assert m["unknown_axes"] == [a for a in axes if a in unknown]
                for a, v in zip(axes, m["values"]):
                    if a in unknown:
                        seen_unknown = True
                        assert v == 0.5
        assert seen_unknown, "the demo cohort should include at least one unknown radar axis"
    finally:
        db.close()
