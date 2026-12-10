"""
POST /teams/generate records a formation run: the fully resolved request
(profile, weights, floor policy, ...) and the partition it produced.

Run with:
    cd backend && python3 -m pytest tests/test_formation_runs.py -q
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.database import FormationRunDB
from app.main import app


def test_generate_records_the_resolved_request_and_partition(demo_db):
    c = TestClient(app)
    body = c.post("/teams/generate", json={"profile": "behavior_only", "team_size": 3}).json()

    db = demo_db()
    run = db.query(FormationRunDB).order_by(FormationRunDB.created_at.desc()).first()
    db.close()
    assert run.profile == "behavior_only" and run.floor_policy == "one_low_per_team"
    assert run.formation_mode == "behavioral"
    assert run.request_json["weights"] == {"skill_coverage": 0.0, "behavioral_compat": 1.0,
                                           "availability_overlap": 0.0, "shared_interests": 0.0}
    assert run.request_json["team_size"] == 3
    assert run.teams_json == [{"team_id": t["id"], "student_ids": [m["student_id"] for m in t["members"]]}
                              for t in body["teams"]]
    assert run.floor_ok == ("true" if body["feasible"] else "false")
