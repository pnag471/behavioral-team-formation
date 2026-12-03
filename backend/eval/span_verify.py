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
TRANSCRIPT_DIR = BACKEND / "eval" / "transcripts" / "synthetic_v1"
RUNS_DIR = BACKEND / "eval" / "results" / "span_verify_runs"
RESULTS = BACKEND / "eval" / "results"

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
    personas = PERSONAS[: args.t]

    with TestClient(app) as c:
        for pid, name, persona, style in personas:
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
            while not complete and len(history) < conversation.MAX_INTERVIEW_HISTORY + 2:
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
                "interview_completed_naturally": complete,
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
            print(f"{pid}: {record['n_student_turns']} student turns, completed={complete}", flush=True)

    files = sorted(TRANSCRIPT_DIR.glob("p*.json"))
    manifest = {"set": "synthetic_v1", "transcripts": {f.stem: sha256_file(f) for f in files}}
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
            "python3 -m eval.span_verify generate --db <scratch.db>",
            "python3 -m eval.span_verify extract --db <scratch.db> --condition prod_t0.1 --k 3",
            "python3 -m eval.span_verify extract --db <scratch.db> --condition t0 --temperature 0 --k 3",
            "python3 -m eval.span_verify measure",
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "span_verify.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (RESULTS / "span_verify.md").write_text(render_md(report))
    print(summary(report))
    return 0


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
    g = sub.add_parser("generate")
    g.add_argument("--db", required=True)
    g.add_argument("--t", type=int, default=len(PERSONAS))
    e = sub.add_parser("extract")
    e.add_argument("--db", required=True)
    e.add_argument("--condition", required=True)
    e.add_argument("--temperature", type=float, default=None, help="default: production EXTRACTION_TEMPERATURE")
    e.add_argument("--k", type=int, default=3)
    sub.add_parser("measure")
    args = p.parse_args(argv)
    return {"generate": generate, "extract": extract, "measure": measure}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
