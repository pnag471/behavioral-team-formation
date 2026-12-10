"""Extraction consistency across K runs, computed offline from span_verify's saved raw outputs.

Uses the production chain unchanged: parse_extraction -> evidence_to_signals -> score.
No LLM calls. Run from backend/:  python3 <this file>
Writes eval/results/extraction_consistency.json
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

BACKEND = Path.cwd()
sys.path.insert(0, str(BACKEND))

from app.conversation import parse_extraction, student_text_from_history, _scorable_dims  # noqa: E402
from app.models import ConversationTurn  # noqa: E402
from scoring.dimension_scorer import get_rubric, score  # noqa: E402
from scoring.interview_adapter import EvidenceItem, evidence_to_signals  # noqa: E402

_ap = argparse.ArgumentParser(description="Extraction consistency across K runs (offline).")
_ap.add_argument("--set", default="synthetic_v1", help="transcript set under eval/transcripts/")
_ap.add_argument("--results", default=None, help="results folder under eval/results/ (default: v1 layout)")
_args = _ap.parse_args()
TDIR = BACKEND / "eval" / "transcripts" / _args.set
if _args.results:
    RUNS = BACKEND / "eval" / "results" / _args.results / "runs"
    OUT = BACKEND / "eval" / "results" / _args.results / "extraction_consistency.json"
else:
    RUNS = BACKEND / "eval" / "results" / "span_verify_runs"
    OUT = BACKEND / "eval" / "results" / "extraction_consistency.json"

rubric = get_rubric()
dims = _scorable_dims(rubric)
transcripts = {p.stem: json.loads(p.read_text()) for p in sorted(TDIR.glob("p*.json"))}


def jaccard(sets):
    u = set().union(*sets)
    return (len(set.intersection(*sets)), len(u))


report = {
    "source": "synthetic" if _args.set.startswith("synthetic") else _args.set,
    "set": _args.set,
    "definitions": {
        "pair_stability": "per transcript, |pairs present in ALL K runs| / |pairs present in ANY run|, "
                          "pairs = distinct (dimension, indicator); pooled = sum of numerators / sum of denominators",
        "pair_stability_accepted": "same, over items the adapter ACCEPTED (what reaches the scorer)",
        "pair_stability_emitted": "same, over all items the model emitted",
        "label_stability": "share of (transcript, scorable dimension) cells whose final scorer label is identical "
                           "in all K runs; a dimension with no signals counts as the label 'unknown'",
        "label_stability_known": "same, restricted to cells that are known (not 'unknown') in at least one run",
        "pairwise_label_agreement": "mean over run pairs (i<j) of the share of cells with equal labels",
    },
    "scorable_dimensions": dims,
    "conditions": {},
}

for cdir in sorted(p for p in RUNS.iterdir() if (p / "condition.json").exists()):
    meta = json.loads((cdir / "condition.json").read_text())
    K = meta["k"]
    acc_num = acc_den = emi_num = emi_den = 0
    lab_stable = lab_total = known_stable = known_total = 0
    pair_agree = {}
    per_t = {}
    skipped = []
    for tid, t in transcripts.items():
        history = [ConversationTurn(**h) for h in t["history"]]
        student_text = student_text_from_history(history)
        acc_sets, emi_sets, labels = [], [], []
        ok = True
        for k in range(1, K + 1):
            rec = json.loads((cdir / f"run{k}" / f"{tid}.json").read_text())
            if rec["endpoint_status"] != 200:
                ok = False
                break
            ext = parse_extraction(rec["raw_response"])
            items = [EvidenceItem(**i.model_dump()) for i in ext.evidence]
            signals, decisions = evidence_to_signals(items, student_text, rubric)
            s = score(signals, rubric)
            emi_sets.append({(i.dimension, i.indicator) for i in items})
            acc_sets.append({(d.item.dimension, d.item.indicator) for d in decisions if d.decision == "accepted"})
            labels.append({d: ("unknown" if d in s["_unknown_dims"] else s[d]) for d in dims})
        if not ok:
            skipped.append(tid)
            continue
        a = jaccard(acc_sets); e = jaccard(emi_sets)
        acc_num += a[0]; acc_den += a[1]; emi_num += e[0]; emi_den += e[1]
        stable_dims = [d for d in dims if len({l[d] for l in labels}) == 1]
        lab_stable += len(stable_dims); lab_total += len(dims)
        known = [d for d in dims if any(l[d] != "unknown" for l in labels)]
        known_total += len(known); known_stable += sum(1 for d in known if d in stable_dims)
        for i, j in combinations(range(K), 2):
            pair_agree.setdefault((i, j), [0, 0])
            pair_agree[(i, j)][0] += sum(1 for d in dims if labels[i][d] == labels[j][d])
            pair_agree[(i, j)][1] += len(dims)
        per_t[tid] = {
            "pairs_accepted_all_runs/any_run": f"{a[0]}/{a[1]}",
            "pairs_emitted_all_runs/any_run": f"{e[0]}/{e[1]}",
            "labels_stable": f"{len(stable_dims)}/{len(dims)}",
            "unstable_dimensions": {d: [l[d] for l in labels] for d in dims if d not in stable_dims},
        }
    pw = [n / d for n, d in pair_agree.values()]
    report["conditions"][cdir.name] = {
        "model": meta["model"], "temperature": meta["temperature"], "K": K,
        "transcripts_used": len(per_t), "transcripts_skipped_endpoint_failure": skipped,
        "pair_stability_accepted": {"num": acc_num, "den": acc_den, "rate": acc_num / acc_den if acc_den else None},
        "pair_stability_emitted": {"num": emi_num, "den": emi_den, "rate": emi_num / emi_den if emi_den else None},
        "label_stability": {"num": lab_stable, "den": lab_total, "rate": lab_stable / lab_total if lab_total else None},
        "label_stability_known": {"num": known_stable, "den": known_total,
                                  "rate": known_stable / known_total if known_total else None},
        "pairwise_label_agreement_mean": sum(pw) / len(pw) if pw else None,
        "per_transcript": per_t,
    }

OUT.write_text(json.dumps(report, indent=2) + "\n")
for c, r in report["conditions"].items():
    print(f"[{c}] T={r['transcripts_used']} skipped={r['transcripts_skipped_endpoint_failure']}")
    for key in ("pair_stability_accepted", "pair_stability_emitted", "label_stability", "label_stability_known"):
        v = r[key]; print(f"  {key}: {v['num']}/{v['den']} = {v['rate']}")
    print(f"  pairwise_label_agreement_mean: {r['pairwise_label_agreement_mean']}")
    for tid, p in r["per_transcript"].items():
        print(f"   {tid}: {p}")
