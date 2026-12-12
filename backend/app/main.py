from __future__ import annotations
from dotenv import load_dotenv
load_dotenv()
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.models import FamiliarityEdge, Student, Team
from app.database import init_db, SessionLocal, StudentDB, FamiliarityDB

# ---------------------------------------------------------------------------
# Lifespan: seed data on startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    db = SessionLocal()
    try:
        existing = db.query(StudentDB).first()
        if not existing:
            seed_path = Path(__file__).parent.parent / "sample_students.json"
            with open(seed_path) as f:
                data = json.load(f)
            for raw in data:
                student = Student(**raw)
                db_student = StudentDB(
                    id=student.id,
                    name=student.name,
                    competence_signature=student.competence_signature.model_dump(),
                    work_rhythm_signature=student.work_rhythm_signature.model_dump(),
                    collaboration_signature=student.collaboration_signature.model_dump(),
                    motivation_layer=student.motivation_layer.model_dump(),
                    confidence_layer=student.confidence_layer.model_dump(),
                )
                db.add(db_student)
            db.commit()

        existing_familiarity = db.query(FamiliarityDB).first()
        if not existing_familiarity:
            from app.familiarity import canonical_pair
            import uuid as _uuid

            familiarity_seed_path = Path(__file__).parent.parent / "sample_familiarity.json"
            if familiarity_seed_path.exists():
                with open(familiarity_seed_path) as f:
                    edges = json.load(f)
                # Only edges between students on this roster: a DB seeded with a
                # different cohort (e.g. the demo DB) gets no dangling sample edges.
                roster = {sid for (sid,) in db.query(StudentDB.id).all()}
                for raw in edges:
                    edge = FamiliarityEdge(**raw)
                    if edge.student_a_id not in roster or edge.student_b_id not in roster:
                        continue
                    a, b = canonical_pair(edge.student_a_id, edge.student_b_id)
                    db.add(FamiliarityDB(
                        id=str(_uuid.uuid4()),
                        student_a_id=a,
                        student_b_id=b,
                        strength=edge.strength,
                        source=edge.source,
                    ))
                db.commit()
    finally:
        db.close()

    yield


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Behavioral Team Formation API",
    description="Research prototype for AI-assisted behavioral team formation",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import routers after app is created to avoid circular imports
from app import behavioral_analysis, matching, explainability, conversation, familiarity, preferences, reproducibility

app.include_router(behavioral_analysis.router)
app.include_router(matching.router)
app.include_router(explainability.router)
app.include_router(conversation.router)
app.include_router(familiarity.router)
app.include_router(preferences.router)
app.include_router(reproducibility.router)


# ---------------------------------------------------------------------------
# Core student routes
# ---------------------------------------------------------------------------
@app.get("/")
def health():
    return {"status": "ok", "service": "behavioral-team-formation"}


@app.get("/students", response_model=List[Student])
def list_students():
    db = SessionLocal()
    try:
        students = db.query(StudentDB).all()
        return [
            Student(
                id=s.id,
                name=s.name,
                competence_signature=s.competence_signature,
                work_rhythm_signature=s.work_rhythm_signature,
                collaboration_signature=s.collaboration_signature,
                motivation_layer=s.motivation_layer,
                confidence_layer=s.confidence_layer,
            )
            for s in students
        ]
    finally:
        db.close()


@app.post("/students", response_model=Student)
def add_student(student: Student):
    db = SessionLocal()
    try:
        db_student = StudentDB(
            id=student.id,
            name=student.name,
            competence_signature=student.competence_signature.model_dump(),
            work_rhythm_signature=student.work_rhythm_signature.model_dump(),
            collaboration_signature=student.collaboration_signature.model_dump(),
            motivation_layer=student.motivation_layer.model_dump(),
            confidence_layer=student.confidence_layer.model_dump(),
        )
        db.add(db_student)
        db.commit()
        return student
    finally:
        db.close()

@app.get("/students/{student_id}", response_model=Student)
def get_student(student_id: str):
        db = SessionLocal()
        try:
            s = db.query(StudentDB).filter(StudentDB.id == student_id).first()
            if not s:
                raise HTTPException(status_code=404, detail="Student not found")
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
        finally:
            db.close()