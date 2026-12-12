"""
Seed the demo database with an evidence-backed cohort.

Every student comes from a stored interview transcript run through the REAL
POST /conversation/extract endpoint (same prompt, response schema, parse,
adapter, deterministic scorer and persistence as production). The demo DB then
holds, per student: the transcript (`responses`), the extraction run with the
raw model response (`extraction_runs`), every evidence item with its verbatim
quote and adapter decision (`evidence_units`), the scored profile
(`profile_versions`, `dimension_scores`) and the student row. Nothing else: the
quote-less sample_students.json cohort is NOT in this DB.

Two sources for the model's extraction output:

  default (replay)  Offline, no API key. A replay client returns the committed raw
                    Gemini response for each transcript, after checking that the
                    model, the temperature and the sha256 of the exact prompt match
                    the recording. A mismatch stops the seed: the recording would
                    not be the model's answer to this prompt.
  --live            Calls Gemini (EXTRACTION_MODEL at EXTRACTION_TEMPERATURE) and
                    writes the recordings that replay uses.

Usage (from backend/):
  python3 -m scripts.seed_demo --db demo.db                 # replay committed recordings
  python3 -m scripts.seed_demo --db demo.db --live          # fresh extraction, rewrite recordings
  DATABASE_URL=sqlite:///./demo.db uvicorn app.main:app --port 8000   # serve the demo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
DEFAULT_SET = "synthetic_demo_v1"


def _paths(set_name: str, recordings: str | None):
    transcripts = BACKEND / "eval" / "transcripts" / set_name
    rec = Path(recordings) if recordings else BACKEND / "eval" / "results" / "demo_extraction" / set_name
    return transcripts, (rec if rec.is_absolute() else BACKEND / rec)


def _load_transcripts(tdir: Path) -> list[dict]:
    manifest = json.loads((tdir / "MANIFEST.json").read_text())
    out = []
    for tid, digest in sorted(manifest["transcripts"].items()):
        p = tdir / f"{tid}.json"
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            sys.exit(f"{p} does not match its MANIFEST hash")
        out.append(json.loads(p.read_text()))
    return out


class ReplayModels:
    """Stands in for client.models. Returns the recorded response for the prompt
    it is given, but only if the call is identical to the recorded one."""

    def __init__(self, record: dict, model: str, temperature: float):
        self.record, self.model, self.temperature = record, model, temperature

    def generate_content(self, model, contents, config):
        rec = self.record
        problems = []
        if model != rec["model_name"]:
            problems.append(f"model {model!r} != recorded {rec['model_name']!r}")
        if config.temperature != rec["temperature"]:
            problems.append(f"temperature {config.temperature} != recorded {rec['temperature']}")
        if hashlib.sha256(contents.encode()).hexdigest() != rec["prompt_hash"]:
            problems.append("prompt sha256 differs from the recorded prompt")
        if problems:
            raise RuntimeError(f"replay refused for {rec['transcript_id']}: " + "; ".join(problems))
        return SimpleNamespace(text=rec["raw_response"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True, help="demo SQLite file to create (must not exist unless --rebuild)")
    ap.add_argument("--set", default=DEFAULT_SET, help="transcript set under eval/transcripts/")
    ap.add_argument("--recordings", default=None,
                    help="dir of recorded extraction responses (default eval/results/demo_extraction/<set>)")
    ap.add_argument("--live", action="store_true", help="call Gemini and (re)write the recordings")
    ap.add_argument("--rebuild", action="store_true", help="delete --db first if it exists")
    args = ap.parse_args(argv)

    db_path = Path(args.db).resolve()
    if db_path.name == "behavioral_team_formation.db":
        sys.exit("refusing to seed the main dev DB; pass a separate demo DB path")
    if db_path.exists():
        if not args.rebuild:
            sys.exit(f"{db_path} exists; pass --rebuild to replace it")
        db_path.unlink()
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"   # for a fresh process; bound explicitly below too

    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    import app.conversation as conversation
    import app.database as dbm
    from app.database import AssessmentDB, Base, ExtractionRunDB
    from app.main import app

    tdir, rec_dir = _paths(args.set, args.recordings)
    transcripts = _load_transcripts(tdir)

    # Bind the demo DB explicitly (the app may already be imported, e.g. under pytest,
    # with its engine on another DB). Every route this uses reads db_module.SessionLocal.
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)   # tables only; the app's startup seeding never runs
    original_session = dbm.SessionLocal
    dbm.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    if args.live:
        rec_dir.mkdir(parents=True, exist_ok=True)
    else:
        missing = [t["id"] for t in transcripts if not (rec_dir / f"{t['id']}.json").exists()]
        if missing:
            sys.exit(f"no recording for {missing} in {rec_dir}; run with --live first")

    client = TestClient(app)   # no context manager: the lifespan (sample-cohort seeding) does not run
    real_get_client = conversation._get_gemini_client
    failures = []
    try:
        for t in transcripts:
            sid = f"demo-{args.set}-{t['id']}"
            if not args.live:
                record = json.loads((rec_dir / f"{t['id']}.json").read_text())
                replay = SimpleNamespace(models=ReplayModels(
                    record, conversation.EXTRACTION_MODEL, conversation.EXTRACTION_TEMPERATURE))
                conversation._get_gemini_client = lambda replay=replay: replay

            db = dbm.SessionLocal()
            try:   # the session row /start would have created; /extract marks it complete
                db.add(AssessmentDB(id=sid, student_id=f"pending_{sid}", status="incomplete",
                                    model_version=conversation.EXTRACTION_MODEL))
                db.commit()
            finally:
                db.close()

            r = client.post("/conversation/extract",
                            params={"session_id": sid, "student_name": t["student_name"]},
                            json=t["history"])
            # /extract names students s<milliseconds>; keep consecutive calls in distinct ms.
            time.sleep(0.005)
            if r.status_code != 200:
                failures.append((t["id"], r.status_code, r.text[:200]))
                print(f"{t['id']}: HTTP {r.status_code} {r.text[:120]}", flush=True)
                continue
            body = r.json()
            print(f"{t['id']} {t['student_name']:8} -> {body['student_id']}  "
                  f"evidence {body['evidence_counts']}  unknown {len(body['under_determined_dims'])}/10",
                  flush=True)

            if args.live:
                db = dbm.SessionLocal()
                try:
                    run = db.get(ExtractionRunDB, body["run_id"])
                    (rec_dir / f"{t['id']}.json").write_text(json.dumps({
                        "transcript_id": t["id"],
                        "set": args.set,
                        "model_name": run.model_name,
                        "temperature": (run.params_json or {}).get("temperature"),
                        "prompt_version": run.prompt_version,
                        "prompt_hash": run.prompt_hash,
                        "rubric_version": run.rubric_version,
                        "raw_response": run.raw_response,   # verbatim, never cleaned
                    }, indent=2, ensure_ascii=False) + "\n")
                finally:
                    db.close()
    finally:
        conversation._get_gemini_client = real_get_client
        dbm.SessionLocal = original_session
        engine.dispose()

    if failures:
        print(f"\n{len(failures)} transcript(s) failed: {failures}")
        return 1
    print(f"\nseeded {len(transcripts)} students into {db_path} "
          f"({'live Gemini' if args.live else 'replayed recordings from ' + str(rec_dir.relative_to(BACKEND))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
