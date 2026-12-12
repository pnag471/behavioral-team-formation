from __future__ import annotations
from typing import List

from fastapi import APIRouter, HTTPException

from app.models import MemberRadarData, RadarData, Student, Team, TeamExplanation, TeamNorm
from app import team_evidence

# No LLM on this router. The team rationale is a deterministic template built from
# the scored evidence (app/team_evidence.py); the language model is used only to
# extract evidence from interview transcripts (POST /conversation/extract).
router = APIRouter(prefix="/teams", tags=["explainability"])

# ---------------------------------------------------------------------------
# Categorical → numeric radar mappings (5 axes)
# labels: Communication, Conflict Handling, Leadership, Accountability, Planning
# ---------------------------------------------------------------------------
_COMM_MAP    = {"async": 0.35, "mixed": 0.65, "sync": 0.90}
_CONFLICT_MAP = {"avoidant": 0.20, "assertive": 0.60, "collaborative": 0.85}
_LEADER_MAP  = {"emergent": 0.30, "facilitative": 0.70, "directive": 0.92}
_ACCOUNT_MAP = {"low": 0.20, "developing": 0.60, "high": 0.90}
_PLAN_MAP    = {"spontaneous": 0.20, "adaptive": 0.60, "planner": 0.90}


_RADAR_AXES = [
    ("communication_style", _COMM_MAP),
    ("conflict_style", _CONFLICT_MAP),
    ("leadership_style", _LEADER_MAP),
    ("accountability", _ACCOUNT_MAP),
    ("planning_style", _PLAN_MAP),
]


def _student_radar_values(student: Student) -> List[float]:
    """Unknown dimensions (no evidence) sit at the 0.5 midpoint rather than at the
    scorer's display default, which would look like a measurement."""
    return [0.5 if dim in student.under_determined_dims else mapping.get(team_evidence.student_label(student, dim), 0.5)
            for dim, mapping in _RADAR_AXES]


def _student_unknown_axes(student: Student) -> List[str]:
    return [dim for dim, _ in _RADAR_AXES if dim in student.under_determined_dims]


def _avg_radar(value_lists: List[List[float]]) -> List[float]:
    n = len(value_lists)
    return [round(sum(col) / n, 3) for col in zip(*value_lists)]

def _db_student_to_model(s) -> Student:
    return Student(
        id=s.id,
        name=s.name,
        competence_signature=s.competence_signature,
        work_rhythm_signature=s.work_rhythm_signature,
        collaboration_signature=s.collaboration_signature,
        motivation_layer=s.motivation_layer,
        confidence_layer=s.confidence_layer,
        under_determined_dims=s.under_determined_dims or [],
    )


def _team_students(db, team_db) -> List[Student]:
    """Team members as Students, in the team's own member order."""
    from app.database import StudentDB
    ids = [m["student_id"] for m in team_db.members]
    rows = {s.id: s for s in db.query(StudentDB).filter(StudentDB.id.in_(ids)).all()}
    return [_db_student_to_model(rows[i]) for i in ids if i in rows]


def _latest_formation_run(db) -> dict | None:
    from app.database import FormationRunDB
    run = db.query(FormationRunDB).order_by(FormationRunDB.created_at.desc(), FormationRunDB.id).first()
    if run is None:
        return None
    return {"id": run.id, "formation_mode": run.formation_mode, "profile": run.profile,
            "floor_policy": run.floor_policy, "request": run.request_json, "teams": run.teams_json}

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/{team_id}", response_model=Team)
def get_team(team_id: str):
    from app.database import SessionLocal, TeamDB
    db = SessionLocal()
    try:
        team = db.query(TeamDB).filter(TeamDB.id == team_id).first()
        if not team:
            raise HTTPException(status_code=404, detail=f"Team '{team_id}' not found.")
        return Team(
            id=team.id,
            members=team.members,
            score_breakdown=team.score_breakdown,
            team_norms=team.team_norms,
        )
    finally:
        db.close()

@router.get("/{team_id}/explanation", response_model=TeamExplanation)
def get_explanation(team_id: str):
    from app.database import SessionLocal, TeamDB, StudentDB
    db = SessionLocal()
    try:
        team_db = db.query(TeamDB).filter(TeamDB.id == team_id).first()
        if not team_db:
            raise HTTPException(status_code=404, detail=f"Team '{team_id}' not found.")
        
        students = _team_students(db, team_db)
        evidence = team_evidence.load_member_evidence(db, [s.id for s in students])
        run = _latest_formation_run(db)
        built = team_evidence.build_explanation(students, evidence, run)
        sb = team_db.score_breakdown
        return TeamExplanation(
            team_id=team_db.id,
            compatibility_score=sb.get("total", 0.0),
            match_confidence=sb.get("match_confidence", 0.0),
            strengths=built["strengths"],
            risks=built["risks"],
            explanation=built["explanation"],
            team_norms=[TeamNorm(**n) for n in team_evidence.suggested_norms(students)],
            floor=built["floor"],
            trait_mix=built["trait_mix"],
            norms_note=team_evidence.NORMS_NOTE,
        )
    finally:
        db.close()

@router.get("/{team_id}/radar", response_model=RadarData)
def get_radar(team_id: str):
    from app.database import SessionLocal, TeamDB, StudentDB
    db = SessionLocal()
    try:
        team_db = db.query(TeamDB).filter(TeamDB.id == team_id).first()
        if not team_db:
            raise HTTPException(status_code=404, detail=f"Team '{team_id}' not found.")
        
        students = _team_students(db, team_db)
        per_member = [_student_radar_values(s) for s in students]
        avg = _avg_radar(per_member) if per_member else [0.5] * 5

        members_radar = [
            MemberRadarData(student_id=s.id, name=s.name, values=vals, unknown_axes=_student_unknown_axes(s))
            for s, vals in zip(students, per_member)
        ]

        return RadarData(values=avg, members_radar=members_radar)
    finally:
        db.close()

@router.get("/{team_id}/evidence")
def get_team_evidence(team_id: str):
    """Deterministic, model-free view of one team: the floor it satisfies (holds /
    holds_vacuously / unknown / violated) and, per member, every scored trait
    label with the accepted verbatim quotes behind it. These are the labels the
    optimizer used; placement optimizes the whole team, so no quote is
    presented as the reason a student was placed."""
    from app.database import SessionLocal, TeamDB
    db = SessionLocal()
    try:
        team_db = db.query(TeamDB).filter(TeamDB.id == team_id).first()
        if not team_db:
            raise HTTPException(status_code=404, detail=f"Team '{team_id}' not found.")
        students = _team_students(db, team_db)
        evidence = team_evidence.load_member_evidence(db, [s.id for s in students])
        run = _latest_formation_run(db)
        policy = run["floor_policy"] if run else "one_low_per_team"
        return {
            "team_id": team_db.id,
            "generated_by": "deterministic_template",
            "formation": None if run is None else {
                "formation_run_id": run["id"], "formation_mode": run["formation_mode"],
                "profile": run["profile"], "floor_policy": run["floor_policy"],
            },
            "floor": team_evidence.floor_status(students, policy),
            "members": [
                {
                    "student_id": s.id,
                    "name": s.name,
                    "evidence_available": evidence[s.id]["evidence_available"],
                    "session_id": evidence[s.id]["session_id"],
                    "run_id": evidence[s.id]["run_id"],
                    "traits": team_evidence.member_trait_evidence(s, evidence[s.id]),
                }
                for s in students
            ],
            "note": ("Quotes are the evidence behind each member's trait labels, which the deterministic "
                     "scorer computed from them. The optimizer places students to optimize whole teams, "
                     "so no single quote is the reason a student was placed."),
        }
    finally:
        db.close()
