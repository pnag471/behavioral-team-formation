"""
Span-verify rate of interview evidence extraction: the fraction of extracted
evidence quotes that pass the adapter's verbatim grounding check.

Three steps (run from backend/). Only `generate` and `extract` call Gemini.

  generate  Build the FIXED transcript set. Synthetic: the REAL interviewer
            (POST /conversation/start and /turn, unchanged) interviews a Gemini
            student persona. Writes eval/transcripts/synthetic_v1/*.json and a
            manifest with sha256 hashes.
  extract   Phase 1. For each transcript, K times per condition, call the REAL
            POST /conversation/extract endpoint (same prompt, response_schema,
            retry and parse) against a scratch DB, then save the raw model
            response the endpoint stored, byte for byte, plus the decisions the
            endpoint stored. Temperature is the module constant
            conversation.EXTRACTION_TEMPERATURE (production 0.1); a condition may
            override it at runtime. No code is changed.
  measure   Phase 2 (deterministic, offline). Re-run the REAL adapter
            (scoring.interview_adapter.evidence_to_signals) over the saved raw
            responses and tally decisions. Cross-checks against the decisions
            the endpoint itself stored.

Definitions:
  E                 evidence items the model emitted (after JSON/schema parse)
  V                 items that passed the verbatim grounding check. The adapter
                    runs the four schema checks first and the verbatim check
                    last, so V = E - (all rejected items). Items later excluded
                    as contradicting / duplicate / over_cap DID pass grounding.
  span_verify_rate  V / E

Usage:
  python3 -m eval.span_verify generate --db /tmp/span_verify.db
  python3 -m eval.span_verify extract  --db /tmp/span_verify.db --condition prod_t0.1 --k 3
  python3 -m eval.span_verify extract  --db /tmp/span_verify.db --condition t0 --temperature 0 --k 3
  python3 -m eval.span_verify measure

  synthetic_v2 (20 personas, interviews stopped at 4-8 student turns):
  python3 -m eval.span_verify generate --set synthetic_v2 --results extraction_eval_synthetic --db /tmp/sv2.db
  python3 -m eval.span_verify extract  --set synthetic_v2 --results extraction_eval_synthetic --db /tmp/sv2.db --condition prod_t0.1 --k 3
  python3 -m eval.span_verify measure  --set synthetic_v2 --results extraction_eval_synthetic
  python3 eval/consistency.py --set synthetic_v2 --results extraction_eval_synthetic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
# Defaults are the v1 layout; --set / --results repoint them (see _configure).
TRANSCRIPT_DIR = BACKEND / "eval" / "transcripts" / "synthetic_v1"
RUNS_DIR = BACKEND / "eval" / "results" / "span_verify_runs"
RESULTS = BACKEND / "eval" / "results"
SET_NAME = "synthetic_v1"

SIM_MODEL = "gemini-3.1-flash-lite"
SIM_TEMPERATURE = 1.0
SIM_MAX_TOKENS = 400
BACKOFF = (15, 30, 60, 120, 240)

SCHEMA_REJECTS = ("unknown_dimension", "indicator_not_allowed", "unknown_strength", "unknown_polarity")
ALL_REJECTS = SCHEMA_REJECTS + ("not_verbatim",)
EXCLUDES = ("contradicting", "duplicate", "over_cap")
TINY_E = 3   # flag transcripts whose mean E per run is at or below this

PERSONAS = [
    ("p01", "Maya", "Very organized planner; reliable, meets deadlines; cooperative and supportive.",
     "Clear, complete spoken sentences with specific examples (course names, dates, tools)."),
    ("p02", "Dev", "Prefers to work alone; does his own part well but rarely coordinates or helps others.",
     "Very terse. One or two short sentences per answer, little detail unless pushed."),
    ("p03", "Sam", "Friendly, somewhat disorganized, means well, sometimes drops the ball.",
     "Rambling speech with fillers (um, like, you know, I mean), self-corrections and restarted sentences."),
    ("p04", "Lena", "Steady contributor, likes clear roles, moderately cooperative.",
     "Raw speech-to-text output: all lowercase, no punctuation at all, run-on sentences, "
     "and one or two words per answer misrecognized as a similar-sounding word."),
    ("p05", "Kenji", "Quiet, prefers a support role, hesitates to ask for help until late.",
     "Non-native English speaker: simple grammar, occasional missing articles or wrong tense, short sentences."),
    ("p06", "Riley", "Claims to be extremely reliable, but the stories told reveal missed deadlines and blaming teammates.",
     "Confident, casual tone. Does not notice the contradictions."),
    ("p07", "Priya", "Conflict-avoidant and accommodating; goes along with the group to keep the peace.",
     "Hedges constantly: I guess, maybe, kind of, I don't know, sort of."),
    ("p08", "Marcus", "Assertive natural leader; takes charge, direct and blunt in disagreements.",
     "Direct, punchy sentences; strong opinions."),
    ("p09", "Jo", "Spontaneous last-minute worker who crams but usually delivers; flexible.",
     "Casual slang, contractions, laid-back."),
    ("p10", "Ana", "Anxious under deadlines, over-prepares, asks for help early, very cooperative.",
     "Apologetic, nervous, sometimes trails off mid-thought."),
    ("p11", "Tom", "Capable but sarcastic; goes on tangents; mid-level accountability.",
     "Jokey, sarcastic asides, uses numbers and specifics mixed with humor."),
    ("p12", "Ife", "Experienced team member with many projects; balanced, reflective.",
     "Long storytelling answers that cover several projects and details in one go."),
]


# synthetic_v2: 20 students with a deliberate spread of trait profiles, each interview
# stopped after a fixed number of student turns (4-8), so several dimensions are never
# discussed and the scorer's "unknown" (not enough information) path is exercised.
# Fields: id, name, persona (behavior to role-play), speaking style, student turns.
# The persona text describes behavior only; nothing tells the simulator to phrase
# answers so they are easy to quote.
PERSONAS_V2 = [
    ("p01", "Aisha", "High initiative: sets up the plan and shared docs in week one and often ends up leading; "
     "reliable and supportive of teammates.",
     "Excited run-on sentences joined with 'and' and 'so', lots of 'like' and 'um', changes direction mid-sentence.", 4),
    ("p02", "Ben", "Low accountability: often misses his own deadlines, tells the team late, and blames the "
     "workload or unclear instructions.",
     "Casual and vague: 'it was fine', 'stuff came up', 'I dunno'; gives few specifics unless pushed.", 5),
    ("p03", "Carmen", "Handles disagreement well: raises objections directly but calmly, proposes a compromise, "
     "and follows up after.",
     "Thinks aloud with self-corrections ('we had, no wait, it was the second project...') and restarted sentences.", 6),
    ("p04", "Dmitri", "Quiet and conflict-avoidant; rarely asks for help and struggles silently until late.",
     "Non-native English speaker: short sentences, missing articles, occasional wrong tense.", 7),
    ("p05", "Elena", "Very cooperative and helpful to teammates, but weak at planning her own part; often late "
     "to start.",
     "Rambling; drifts into off-topic tangents (her roommate, a TV show) before getting back to the question.", 8),
    ("p06", "Faisal", "Directive leader who assigns tasks; under deadline pressure becomes controlling and "
     "redoes others' work.",
     "Short punchy sentences, strong opinions, interrupts himself with asides.", 4),
    ("p07", "Grace", "Steady, dependable contributor who prefers clear roles; moderately communicative.",
     "Raw speech-to-text output: all lowercase, no punctuation, run-ons, and a word or two per answer "
     "misrecognized as a similar-sounding word.", 5),
    ("p08", "Hiro", "Procrastinator who crams the night before but usually delivers; flexible about roles.",
     "Laid-back slang and contractions ('lowkey', 'kinda', 'gonna'); jokes around.", 6),
    ("p09", "Imani", "Speaks up about problems and makes space for quieter teammates (high psychological-safety "
     "contribution); reflective.",
     "Hedges constantly: 'I guess', 'maybe', 'sort of', 'I don't know if that makes sense'.", 7),
    ("p10", "Jake", "Has barely worked in teams; mostly did solo projects and has little to say about teamwork.",
     "Vague and minimal: 'I don't really remember', 'it was normal I guess'; sometimes doesn't answer the question asked.", 8),
    ("p11", "Kavya", "Gets anxious under deadline stress; asks for help early and over-prepares; very cooperative.",
     "Apologetic and nervous; trails off mid-thought and says 'sorry, what was the question again'.", 4),
    ("p12", "Liam", "Dominates discussions and dismisses others' ideas, but describes himself as a great "
     "collaborator and doesn't notice the contradiction.",
     "Confident, fast, uses 'honestly' and 'obviously' a lot.", 5),
    ("p13", "Mei", "Balanced, experienced team member across many projects; neither notably high nor low on anything.",
     "Long storytelling answers that mix details from two or three different projects in one go.", 6),
    ("p14", "Nate", "Claims to be extremely reliable, but his stories reveal missed deadlines and blaming teammates.",
     "Casual and confident; contradicts himself without noticing.", 7),
    ("p15", "Olu", "Natural mediator who calms conflicts and gets people to agree; cooperative.",
     "Calm, uses 'like' and 'you know' a lot, pauses with 'um'.", 8),
    ("p16", "Paula", "Mostly talks about her part-time job and club sports team instead of class projects; "
     "average teamwork habits.",
     "Chatty and off-topic; answers a different question than the one asked about half the time.", 4),
    ("p17", "Quinn", "Communicates rarely and only asynchronously; does solid work but goes silent for days.",
     "Raw speech-to-text: lowercase, no punctuation, very terse.", 5),
    ("p18", "Rosa", "High initiative and takes on too much, then burns out near deadlines and gets short with people.",
     "Self-corrects a lot and restarts sentences; 'actually, no, let me back up'.", 6),
    ("p19", "Sanjay", "Low accountability but honest about it: admits he often does the minimum and lets others carry.",
     "Non-native English speaker; simple grammar, candid tone.", 7),
    ("p20", "Tess", "Talks about feelings and preferences rather than what she actually did; few concrete examples.",
     "Abstract and vague: 'I just feel like teamwork is about vibes', 'I like when everyone is respectful'.", 8),
]

# synthetic_demo_v1: the same 20 v2 personas, but every interview runs to completion
# (the interviewer's own close, or the MAX_INTERVIEW_HISTORY backstop). Used to seed
# the demo cohort; separate from synthetic_v2 so the paper's v2 numbers are untouched.
PERSONAS_DEMO = [p[:4] for p in PERSONAS_V2]

SETS = {"synthetic_v1": PERSONAS, "synthetic_v2": PERSONAS_V2, "synthetic_demo_v1": PERSONAS_DEMO}


def _configure(args) -> None:
    """Point the module paths at --set and --results."""
    global TRANSCRIPT_DIR, RUNS_DIR, RESULTS, SET_NAME
    SET_NAME = args.set
    TRANSCRIPT_DIR = BACKEND / "eval" / "transcripts" / args.set
    if args.results:
        RESULTS = BACKEND / "eval" / "results" / args.results
        RUNS_DIR = RESULTS / "runs"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def _setup_db(db_path: str) -> None:
    """Point the app at a scratch DB BEFORE app.* is imported. Never the tracked DB."""
    resolved = Path(db_path).resolve()
    if resolved.name == "behavioral_team_formation.db":
        sys.exit("refusing to use the tracked behavioral_team_formation.db; pass a scratch --db path")
    os.environ["DATABASE_URL"] = f"sqlite:///{resolved}"


def _retryable(e: Exception) -> bool:
    s = str(e)
    return getattr(e, "code", None) in (429, 503) or "429" in s or "503" in s or "UNAVAILABLE" in s


def _with_backoff(fn, label: str):
    for attempt, wait in enumerate((0,) + BACKOFF):
        if wait:
            print(f"    {label}: retryable error, waiting {wait}s (attempt {attempt + 1})", flush=True)
            time.sleep(wait)
        try:
            return fn()
        except Exception as e:
            if not _retryable(e) or attempt == len(BACKOFF):
                raise
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

def closed_by(history: list, complete: bool, max_history: int) -> str:
    """How an interview transcript ended.

    turn_cap           /turn's MAX_INTERVIEW_HISTORY backstop closed it: the request that
                       completed it already carried >= max_history messages (history minus
                       the closing interviewer line).
    interviewer        the interviewer model closed it itself.
    stopped_at_target  the harness stopped it at a fixed student-turn count (synthetic_v2).
    """
    if not complete:
        return "stopped_at_target"
    return "turn_cap" if len(history) - 1 >= max_history else "interviewer"


def _sim_system(name: str, persona: str, style: str) -> str:
    return (
        f"You are role-playing {name}, a university student, being interviewed by voice about how you "
        f"work in teams. Persona: {persona} Speaking style: {style}\n"
        "Your reply is what a speech-to-text system transcribed while you spoke aloud. Answer only the "
        "interviewer's latest message, in the first person. Make up concrete, plausible details from your "
        "own (fictional) student experience and stay consistent with what you said earlier. Output only "
        "your spoken words: no name label, no quotation marks, no stage directions, no markdown."
    )


def generate(args) -> int:
    _setup_db(args.db)
    from fastapi.testclient import TestClient
    from google.genai import types
    import app.conversation as conversation
    from app.main import app

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    client = conversation._get_gemini_client()
    personas = [p if len(p) == 5 else (*p, None) for p in SETS[SET_NAME][: args.t]]

    with TestClient(app) as c:
        for pid, name, persona, style, max_student_turns in personas:
            out = TRANSCRIPT_DIR / f"{pid}.json"
            if out.exists():
                print(f"{pid}: exists, skipping")
                continue
            print(f"{pid} ({name}): interviewing", flush=True)
            start = _with_backoff(lambda: c.post("/conversation/start", json={"student_name": name}),
                                  f"{pid} start")
            start.raise_for_status()
            sid = start.json()["session_id"]
            history = [{"role": "interviewer", "content": start.json()["message"]}]
            system = _sim_system(name, persona, style)
            complete = False
            def _student_turns():
                return sum(1 for t in history if t["role"] == "student")
            while (not complete and len(history) < conversation.MAX_INTERVIEW_HISTORY + 2
                   and (max_student_turns is None or _student_turns() < max_student_turns)):
                convo = "".join(f"{'Interviewer' if t['role'] == 'interviewer' else name}: {t['content']}\n\n"
                                for t in history)
                sim = _with_backoff(lambda: client.models.generate_content(
                    model=SIM_MODEL,
                    contents=convo + f"Reply as {name}.",
                    config=types.GenerateContentConfig(system_instruction=system, temperature=SIM_TEMPERATURE,
                                                       max_output_tokens=SIM_MAX_TOKENS),
                ), f"{pid} student")
                reply = (sim.text or "").strip()
                if not reply:
                    raise RuntimeError(f"{pid}: empty simulated student reply")
                body_history = history + [{"role": "student", "content": reply}]
                r = _with_backoff(lambda: c.post("/conversation/turn", json={
                    "session_id": sid, "student_name": name, "message": reply, "history": body_history,
                }), f"{pid} turn")
                r.raise_for_status()
                history = body_history + [{"role": "interviewer", "content": r.json()["message"]}]
                complete = r.json()["is_complete"]
            record = {
                "id": pid,
                "student_name": name,
                "source": "synthetic",
                "persona": persona,
                "speaking_style": style,
                "interview_completed_naturally": closed_by(history, complete, conversation.MAX_INTERVIEW_HISTORY) == "interviewer",
                "closed_by": closed_by(history, complete, conversation.MAX_INTERVIEW_HISTORY),
                "stopped_at_student_turns": max_student_turns,
                "n_student_turns": sum(1 for t in history if t["role"] == "student"),
                "history": history,
                "generation": {
                    "interviewer": "real POST /conversation/start + /conversation/turn (prompts/interview_system.txt)",
                    "student_simulator_model": SIM_MODEL,
                    "student_simulator_temperature": SIM_TEMPERATURE,
                    "student_simulator_system_prompt": system,
                },
            }
            out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
            print(f"{pid}: {record['n_student_turns']} student turns, closed_by={record['closed_by']}", flush=True)

    files = sorted(TRANSCRIPT_DIR.glob("p*.json"))
    manifest = {"set": SET_NAME, "transcripts": {f.stem: sha256_file(f) for f in files}}
    (TRANSCRIPT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest: {len(files)} transcripts")
    return 0


# ---------------------------------------------------------------------------
# extract (phase 1)
# ---------------------------------------------------------------------------

def _load_transcripts():
    manifest = json.loads((TRANSCRIPT_DIR / "MANIFEST.json").read_text())
    out = []
    for tid, digest in sorted(manifest["transcripts"].items()):
        p = TRANSCRIPT_DIR / f"{tid}.json"
        if sha256_file(p) != digest:
            sys.exit(f"{p} does not match its MANIFEST hash; the fixed set changed")
        out.append(json.loads(p.read_text()))
    return manifest, out


def extract(args) -> int:
    _setup_db(args.db)
    from fastapi.testclient import TestClient
    import app.conversation as conversation
    import app.database as dbm
    from app.database import EvidenceUnitDB, ExtractionRunDB
    from app.main import app
    from scoring.dimension_scorer import get_rubric

    _, transcripts = _load_transcripts()
    production_temperature = conversation.EXTRACTION_TEMPERATURE
    temperature = production_temperature if args.temperature is None else args.temperature

    cond_dir = RUNS_DIR / args.condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    schema = conversation.build_response_schema(get_rubric())
    (cond_dir / "response_schema.json").write_text(
        json.dumps(schema.model_dump(mode="json", exclude_none=True), indent=2, sort_keys=True) + "\n")

    conversation.EXTRACTION_TEMPERATURE = temperature   # runtime override only; restored below
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            for k in range(1, args.k + 1):
                run_dir = cond_dir / f"run{k}"
                run_dir.mkdir(exist_ok=True)
                for t in transcripts:
                    out = run_dir / f"{t['id']}.json"
                    if out.exists():
                        continue
                    attempts = []
                    for attempt, wait in enumerate((0,) + BACKOFF):
                        if wait:
                            time.sleep(wait)
                        sid = f"spanverify-{args.condition}-run{k}-{t['id']}-a{attempt}"
                        r = c.post("/conversation/extract",
                                   params={"session_id": sid, "student_name": t["student_name"]},
                                   json=t["history"])
                        db = dbm.SessionLocal()
                        try:
                            run = (db.query(ExtractionRunDB).filter(ExtractionRunDB.session_id == sid)
                                   .order_by(ExtractionRunDB.created_at.desc()).first())
                            err = (run.params_json or {}).get("error") if run else None
                            attempts.append({"session_id": sid, "status": r.status_code, "error": err})
                            if r.status_code == 200 or not (err and _retryable(Exception(err))):
                                break
                            print(f"    {args.condition} run{k} {t['id']}: {err[:80]} -> retry", flush=True)
                        finally:
                            db.close()
                    db = dbm.SessionLocal()
                    try:
                        units = db.query(EvidenceUnitDB).filter(EvidenceUnitDB.run_id == run.id).all() if run else []
                        stored = sorted(
                            [{"dimension": u.trait, "indicator": u.rubric_indicator, "polarity": u.polarity,
                              "strength": u.strength, "quote": u.span, "decision": u.decision} for u in units],
                            key=lambda d: json.dumps(d, sort_keys=True))
                        record = {
                            "transcript_id": t["id"],
                            "condition": args.condition,
                            "k": k,
                            "endpoint_status": r.status_code,
                            "attempts": attempts,
                            "run_id": run.id if run else None,
                            "model_name": run.model_name if run else None,
                            "temperature": (run.params_json or {}).get("temperature") if run else None,
                            "prompt_version": run.prompt_version if run else None,
                            "prompt_hash": run.prompt_hash if run else None,
                            "rubric_version": run.rubric_version if run else None,
                            "raw_response": run.raw_response if run else None,   # verbatim, never cleaned
                            "endpoint_stored_decisions": stored,
                        }
                    finally:
                        db.close()
                    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
                    print(f"{args.condition} run{k} {t['id']}: HTTP {r.status_code}, "
                          f"{len(record['endpoint_stored_decisions'])} items", flush=True)
    finally:
        conversation.EXTRACTION_TEMPERATURE = production_temperature
    meta = {"condition": args.condition, "temperature": temperature,
            "production_temperature": production_temperature, "k": args.k,
            "model": conversation.EXTRACTION_MODEL}
    (cond_dir / "condition.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------------------
# measure (phase 2, deterministic)
# ---------------------------------------------------------------------------

def _git(*a) -> str:
    try:
        return subprocess.run(["git", *a], cwd=BACKEND, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:
        return f"unavailable ({e})"


def measure(args) -> int:
    from app.conversation import parse_extraction, student_text_from_history
    from app.models import ConversationTurn
    from scoring.dimension_scorer import get_rubric
    from scoring.interview_adapter import EvidenceItem, evidence_to_signals

    rubric = get_rubric()
    manifest, transcripts = _load_transcripts()
    by_id = {t["id"]: t for t in transcripts}
    conditions = sorted(p.name for p in RUNS_DIR.iterdir() if (p / "condition.json").exists())
    report = {"definitions": {
        "E": "evidence items the model emitted (after JSON/schema parse)",
        "V": "items that passed the adapter's verbatim grounding check = E - all rejected items "
             "(verbatim is the adapter's last rejection check; excluded items passed it)",
        "span_verify_rate": "V / E",
        "verbatim": "quote is a substring of the student's turns after normalize_text "
                    "(casefold, curly->straight quotes, whitespace collapsed); no fuzzy matching",
    }, "conditions": {}}

    for cond in conditions:
        meta = json.loads((RUNS_DIR / cond / "condition.json").read_text())
        runs, per_transcript_E = [], {tid: [] for tid in by_id}
        raw_by_transcript = {tid: [] for tid in by_id}
        for k in range(1, meta["k"] + 1):
            tally, E, parse_failures, endpoint_mismatch, failed = Counter(), 0, [], [], []
            not_verbatim_examples = []
            for tid, t in sorted(by_id.items()):
                rec = json.loads((RUNS_DIR / cond / f"run{k}" / f"{tid}.json").read_text())
                raw_by_transcript[tid].append(rec["raw_response"])
                if rec["endpoint_status"] != 200:
                    failed.append({"transcript": tid, "status": rec["endpoint_status"], "attempts": rec["attempts"]})
                try:
                    extraction = parse_extraction(rec["raw_response"])
                except ValueError as e:
                    parse_failures.append({"transcript": tid, "error": str(e)[:200]})
                    continue
                items = [EvidenceItem(**i.model_dump()) for i in extraction.evidence]
                history = [ConversationTurn(**h) for h in t["history"]]
                _, decisions = evidence_to_signals(items, student_text_from_history(history), rubric)
                E += len(items)
                per_transcript_E[tid].append(len(items))
                tally.update(d.decision for d in decisions)
                for d in decisions:
                    if d.decision == "rejected:not_verbatim":
                        not_verbatim_examples.append({"transcript": tid, "quote": d.item.quote,
                                                      "dimension": d.item.dimension})
                mine = sorted([{"dimension": d.item.dimension, "indicator": d.item.indicator,
                                "polarity": d.item.polarity, "strength": d.item.strength,
                                "quote": d.item.quote, "decision": d.decision} for d in decisions],
                              key=lambda x: json.dumps(x, sort_keys=True))
                if rec["endpoint_status"] == 200 and mine != rec["endpoint_stored_decisions"]:
                    endpoint_mismatch.append(tid)
            rejected = {r: tally.get(f"rejected:{r}", 0) for r in ALL_REJECTS}
            excluded = {x: tally.get(f"excluded:{x}", 0) for x in EXCLUDES}
            V = E - sum(rejected.values())
            reached = E - sum(rejected[r] for r in SCHEMA_REJECTS)
            runs.append({
                "k": k, "E": E, "V": V,
                "span_verify_rate": V / E if E else None,
                "reached_verbatim_check": reached,
                "rate_among_items_reaching_check": V / reached if reached else None,
                "accepted": tally.get("accepted", 0),
                "rejected": rejected, "excluded": excluded,
                "endpoint_failures": failed, "parse_failures": parse_failures,
                "phase2_vs_endpoint_decision_mismatches": endpoint_mismatch,
                "not_verbatim_items": not_verbatim_examples,
            })
        rates = [r["span_verify_rate"] for r in runs if r["span_verify_rate"] is not None]
        E_tot = sum(r["E"] for r in runs)
        V_tot = sum(r["V"] for r in runs)
        identical_raw = sum(1 for v in raw_by_transcript.values() if len(set(v)) == 1)
        report["conditions"][cond] = {
            "model": meta["model"], "temperature": meta["temperature"],
            "production_temperature": meta["production_temperature"], "K": meta["k"],
            "runs": runs,
            "rate_mean_over_runs": sum(rates) / len(rates) if rates else None,
            "rate_min": min(rates) if rates else None, "rate_max": max(rates) if rates else None,
            "pooled": {"E": E_tot, "V": V_tot, "rate": V_tot / E_tot if E_tot else None},
            "per_transcript_E": per_transcript_E,
            "tiny_E_transcripts": sorted(tid for tid, es in per_transcript_E.items()
                                         if es and sum(es) / len(es) <= TINY_E),
            "transcripts_with_identical_raw_output_across_K": f"{identical_raw}/{len(by_id)}",
        }

    report["transcripts"] = {
        "T": len(transcripts), "source": "synthetic", "set": manifest["set"],
        "stopped_at_student_turns": {t["id"]: t.get("stopped_at_student_turns") for t in transcripts},
        "dir": str(TRANSCRIPT_DIR.relative_to(BACKEND)),
        "sha256": manifest["transcripts"],
        "student_turns": {t["id"]: t["n_student_turns"] for t in transcripts},
        "completed_naturally": {t["id"]: t["interview_completed_naturally"] for t in transcripts},
        "personas": {t["id"]: {"persona": t["persona"], "speaking_style": t["speaking_style"]} for t in transcripts},
    }
    files = ["app/conversation.py", "scoring/interview_adapter.py", "../prompts/evidence_extraction.txt",
             "traits/rubric_v1.yaml", "scoring/dimension_scorer.py"]
    try:
        import google.genai as genai
        genai_version = genai.__version__
    except Exception:
        genai_version = "unknown"
    report["provenance"] = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "pipeline_files_modified_vs_commit": _git("status", "--porcelain", "--", *files) or "none",
        "pipeline_file_sha256": {f: sha256_file(BACKEND / f) for f in files if (BACKEND / f).exists()},
        "google_genai": genai_version,
        "python": platform.python_version(),
        "commands": [
            f"python3 -m eval.span_verify generate --set {SET_NAME}{_res_flag(args)} --db <scratch.db>",
            f"python3 -m eval.span_verify extract --set {SET_NAME}{_res_flag(args)} --db <scratch.db> "
            "--condition prod_t0.1 --k 3",
            f"python3 -m eval.span_verify measure --set {SET_NAME}{_res_flag(args)}",
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "span_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (RESULTS / "span_verify.md").write_text(render_md(report))
    print(summary(report))
    return 0


def _res_flag(args) -> str:
    return f" --results {args.results}" if args.results else ""


def _pct(x):
    return "n/a" if x is None else f"{x:.2%}"


def summary(r: dict) -> str:
    T = r["transcripts"]["T"]
    lines = ["=" * 70, "SPAN-VERIFY SUMMARY", "=" * 70,
             f"T = {T} transcripts ({r['transcripts']['source']}, set {r['transcripts']['set']})"]
    for cond, c in r["conditions"].items():
        lines.append(f"\n[{cond}] model {c['model']}, temperature {c['temperature']} "
                     f"(production {c['production_temperature']}), K = {c['K']}")
        for run in c["runs"]:
            lines.append(f"  run {run['k']}: E={run['E']:<4} V={run['V']:<4} rate={_pct(run['span_verify_rate'])}  "
                         f"rejected={run['rejected']}  excluded={run['excluded']}  "
                         f"endpoint failures={len(run['endpoint_failures'])} parse failures={len(run['parse_failures'])} "
                         f"phase2!=endpoint={len(run['phase2_vs_endpoint_decision_mismatches'])}")
        lines.append(f"  mean rate {_pct(c['rate_mean_over_runs'])} (min {_pct(c['rate_min'])}, max {_pct(c['rate_max'])}); "
                     f"pooled {c['pooled']['V']}/{c['pooled']['E']} = {_pct(c['pooled']['rate'])}")
        lines.append(f"  identical raw output across K: {c['transcripts_with_identical_raw_output_across_K']} transcripts; "
                     f"tiny-E transcripts (mean E <= {TINY_E}): {c['tiny_E_transcripts'] or 'none'}")
    lines.append("=" * 70)
    return "\n".join(lines)


def render_md(r: dict) -> str:
    md = ["# Span-verify rate (interview evidence extraction)", "",
          "**What this measures.** The fraction of evidence quotes the model extracted that pass the adapter's "
          "verbatim grounding check (the quote appears in the student's own turns). It does NOT measure whether "
          "a quote was tagged to the right dimension, indicator, polarity or strength: grounding is not validity.",
          "", "**Definitions.**", ""]
    md += [f"- `{k}`: {v}" for k, v in r["definitions"].items()]
    t = r["transcripts"]
    md += ["", f"**Transcripts.** T = {t['T']}, **synthetic** (`{t['dir']}`): the real interviewer "
           "(`/conversation/start` + `/turn`) interviewing a Gemini-simulated student persona. Model-written "
           "student text may make grounding look cleaner than real speech would. Hashes are in `MANIFEST.json`.", ""]
    for cond, c in r["conditions"].items():
        md += [f"## Condition `{cond}`: {c['model']}, temperature {c['temperature']} "
               f"(production {c['production_temperature']}), K = {c['K']}", "",
               "| run | E | V | span-verify rate | not_verbatim | other rejects | contradicting | duplicate | over_cap |",
               "|---|---|---|---|---|---|---|---|---|"]
        for run in c["runs"]:
            other = sum(v for k, v in run["rejected"].items() if k != "not_verbatim")
            md.append(f"| {run['k']} | {run['E']} | {run['V']} | {_pct(run['span_verify_rate'])} | "
                      f"{run['rejected']['not_verbatim']} | {other} | {run['excluded']['contradicting']} | "
                      f"{run['excluded']['duplicate']} | {run['excluded']['over_cap']} |")
        md += ["", f"Mean over runs: **{_pct(c['rate_mean_over_runs'])}** (min {_pct(c['rate_min'])}, "
               f"max {_pct(c['rate_max'])}). Pooled: {c['pooled']['V']}/{c['pooled']['E']} = {_pct(c['pooled']['rate'])}.",
               f"Identical raw model output across the K runs: {c['transcripts_with_identical_raw_output_across_K']} transcripts.",
               f"Transcripts with mean E <= {TINY_E}: {', '.join(c['tiny_E_transcripts']) or 'none'}.", ""]
    p = r["provenance"]
    md += ["## Provenance", "", f"- git: `{p['git_branch']}` @ `{p['git_commit']}`; pipeline files modified vs commit: "
           f"{p['pipeline_files_modified_vs_commit']}", f"- google-genai {p['google_genai']}, Python {p['python']}",
           "- commands:"] + [f"  - `{cmd}`" for cmd in p["commands"]] + [""]
    return "\n".join(md)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--set", default="synthetic_v1", choices=sorted(SETS),
                        help="transcript set under eval/transcripts/ (default synthetic_v1)")
    common.add_argument("--results", default=None,
                        help="results folder under eval/results/ (default: the v1 layout)")
    g = sub.add_parser("generate", parents=[common])
    g.add_argument("--db", required=True)
    g.add_argument("--t", type=int, default=None, help="first T personas of the set (default: all)")
    e = sub.add_parser("extract", parents=[common])
    e.add_argument("--db", required=True)
    e.add_argument("--condition", required=True)
    e.add_argument("--temperature", type=float, default=None, help="default: production EXTRACTION_TEMPERATURE")
    e.add_argument("--k", type=int, default=3)
    sub.add_parser("measure", parents=[common])
    args = p.parse_args(argv)
    _configure(args)
    return {"generate": generate, "extract": extract, "measure": measure}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
