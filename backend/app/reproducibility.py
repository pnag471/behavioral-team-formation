"""
POST /teams/rescore: re-score the stored cohort with the model off and check
that the profiles and the teams come back identical.

For every student in the latest formation run:
  1. rescore_run(): re-run the adapter's verbatim check and the deterministic
     scorer over the evidence stored for that student's extraction run. No LLM.
  2. compare the result with the profile stored at extraction time
     (profile_versions.signature_json) and with the student row's labels.
Then re-run form_teams() with exactly the request stored with that formation
run, on the re-scored students, and compare the partition with the stored
teams. Nothing is written: this endpoint only reads and recomputes.

Students with no stored extraction (e.g. the sample_students.json cohort) are
reported as not re-scorable and enter formation with their stored labels.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Dict, List

from fastapi import APIRouter, HTTPException

from app.models import FamiliarityEdge, PreferenceEntry, Student, TeamGenerationRequest

router = APIRouter(prefix="/teams", tags=["reproducibility"])

_LABEL_FIELDS = ("collaboration_signature", "work_rhythm_signature")


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _labels(row) -> dict:
    from app.team_evidence import scorable_dims, student_label
    s = _as_student(row)
    return {d: student_label(s, d) for d in scorable_dims()}


def _as_student(row) -> Student:
    return Student(
        id=row.id, name=row.name,
        competence_signature=row.competence_signature or {},
        work_rhythm_signature=row.work_rhythm_signature or {},
        collaboration_signature=row.collaboration_signature or {},
        motivation_layer=row.motivation_layer or {},
        confidence_layer=row.confidence_layer or {},
        under_determined_dims=row.under_determined_dims or [],
    )


def _partition(teams: List[List[str]]) -> frozenset:
    return frozenset(frozenset(t) for t in teams)


@router.post("/rescore")
def rescore_teams():
    from app.conversation import rescore_run
    from app.database import (
        FamiliarityDB, FormationRunDB, PreferenceDB, ProfileVersionDB, SessionLocal, StudentDB,
    )
    from app.matching import form_teams
    from scoring.apply import apply_scored_to_student

    db = SessionLocal()
    try:
        run = db.query(FormationRunDB).order_by(FormationRunDB.created_at.desc(), FormationRunDB.id).first()
        if run is None:
            raise HTTPException(status_code=404, detail="No formation run is stored yet; generate teams first.")
        if run.formation_mode != "behavioral":
            raise HTTPException(status_code=422, detail=(
                f"The latest teams were formed in '{run.formation_mode}' mode; only behavioral formation "
                f"is deterministic and can be re-scored."))

        stored_ids = [sid for t in run.teams_json for sid in t["student_ids"]]
        rows = {r.id: r for r in db.query(StudentDB).filter(StudentDB.id.in_(stored_ids)).all()}
        missing = [sid for sid in stored_ids if sid not in rows]
        if missing:
            raise HTTPException(status_code=409, detail=f"Students in the stored teams no longer exist: {missing}")

        students: List[Student] = []
        per_student: List[Dict[str, object]] = []
        for sid in sorted(stored_ids):
            row = rows[sid]
            pv = (db.query(ProfileVersionDB).filter(ProfileVersionDB.student_id == sid)
                  .order_by(ProfileVersionDB.created_at.desc(), ProfileVersionDB.id).first())
            if pv is None:
                students.append(_as_student(row))
                per_student.append({"student_id": sid, "name": row.name, "rescored": False,
                                    "reason": "no stored extraction run for this profile"})
                continue

            scored = rescore_run(pv.run_id, db=db)          # adapter + scorer over stored evidence; no LLM
            unknown = list(scored["_unknown_dims"])
            rebuilt = SimpleNamespace(**{f: dict(getattr(row, f) or {}) for f in _LABEL_FIELDS},
                                      confidence_layer={}, under_determined_dims=[])
            apply_scored_to_student(rebuilt, scored, unknown)
            fresh = _as_student(SimpleNamespace(
                id=row.id, name=row.name, competence_signature=row.competence_signature,
                motivation_layer=row.motivation_layer, confidence_layer=rebuilt.confidence_layer,
                work_rhythm_signature=rebuilt.work_rhythm_signature,
                collaboration_signature=rebuilt.collaboration_signature,
                under_determined_dims=rebuilt.under_determined_dims))
            students.append(fresh)

            stored_labels, fresh_labels = _labels(row), _labels(fresh)
            per_student.append({
                "student_id": sid, "name": row.name, "rescored": True, "run_id": pv.run_id,
                "profile_identical": _canonical(scored) == _canonical(pv.signature_json),
                "labels_identical": stored_labels == fresh_labels,
                "label_differences": {d: {"stored": stored_labels[d], "rescored": fresh_labels[d]}
                                      for d in stored_labels if stored_labels[d] != fresh_labels[d]},
            })

        request = TeamGenerationRequest(**run.request_json)
        edges = [FamiliarityEdge(student_a_id=r.student_a_id, student_b_id=r.student_b_id,
                                 strength=r.strength, source=r.source) for r in db.query(FamiliarityDB).all()]
        prefs = [PreferenceEntry(student_id=r.student_id, direction=r.direction,
                                 target_student_id=r.target_student_id,
                                 target_characteristic=r.target_characteristic, rank=r.rank,
                                 priority=r.priority or "normal", reason_category=r.reason_category,
                                 source=r.source) for r in db.query(PreferenceDB).all()]
        groups, _ = form_teams(students, request, edges, prefs)
        rescored_teams = [[s.id for s in g] for g in groups]
        stored_teams = [t["student_ids"] for t in run.teams_json]

        names = {sid: rows[sid].name for sid in stored_ids}
        rescored = [p for p in per_student if p["rescored"]]
        return {
            "model_calls": 0,
            "formation_run_id": run.id,
            "profile": run.profile,
            "floor_policy": run.floor_policy,
            "students_total": len(per_student),
            "students_rescored": len(rescored),
            "profiles_identical": sum(1 for p in rescored if p["profile_identical"] and p["labels_identical"]),
            "teams_identical": _partition(rescored_teams) == _partition(stored_teams),
            "stored_teams": [[names[s] for s in t] for t in stored_teams],
            "rescored_teams": [[names[s] for s in t] for t in rescored_teams],
            "students": per_student,
            "method": ("Re-ran the adapter's verbatim check and the deterministic scorer over each student's "
                       "stored evidence (no language model), then re-ran team formation with the stored "
                       "request. Teams are compared as sets of members, so team order does not matter."),
        }
    finally:
        db.close()
