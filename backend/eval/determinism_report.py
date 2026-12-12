"""
Determinism figures for the paper (offline; no LLM, no network, no DB).

Reuses determinism_harness's own pieces, so nothing about formation is
reimplemented here:
  * harness._form                       -> the real app.matching.form_teams
  * harness._fresh_process_partition    -> form_teams in a fresh `python -m` process
  * harness.random_shuffle_former       -> the shuffle baseline

Adds what the harness does not report: identical-to-run-1 counts, the
baseline's differ fraction, explicit PYTHONHASHSEED values (the harness uses
0..k-1, and 0 DISABLES hash randomization), and a JSON + Markdown record.

Definitions:
  partition  = the set of teams, each team the set of its student ids
               (frozenset of frozensets), so neither team order nor member
               order matters.
  identical  = two partitions are equal under that definition.

Usage (from backend/):
    python3 -m eval.determinism_report eval/results/cohort_n20_seed7.json --runs 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import FrozenSet, List, Optional

from eval import determinism_harness as harness
from eval.cohort import load_cohort

PartitionSet = FrozenSet[FrozenSet[str]]

DEFAULT_HASHSEEDS = [1, 2, 3, 17, 42, 12345]

DEFINITION = (
    "A partition is the set of teams, each team the set of its student IDs "
    "(compared as a frozenset of frozensets), so neither team order nor member "
    "order matters. Two runs are identical iff their partitions are equal under "
    "this definition."
)


def as_set(teams) -> PartitionSet:
    return frozenset(frozenset(t) for t in teams)


def to_list(p: PartitionSet) -> List[List[str]]:
    return sorted(sorted(t) for t in p)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=harness.BACKEND_DIR,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception as e:  # report, don't guess
        return f"unavailable ({e})"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Produce determinism figures for the paper.")
    p.add_argument("cohort")
    p.add_argument("--runs", type=int, default=100, help="R: in-process runs (default 100)")
    p.add_argument("--team-size", type=int, default=harness.DEFAULT_TEAM_SIZE)
    p.add_argument("--hashseeds", type=int, nargs="+", default=DEFAULT_HASHSEEDS)
    p.add_argument("--shuffle-input", type=int, default=20,
                   help="extra: real system on K shuffled input orders (default 20; 0 = off)")
    p.add_argument("--generator-cmd", default="", help="recorded verbatim in the output")
    p.add_argument("--out", default="eval/results")
    args = p.parse_args(argv)

    cohort_path = Path(args.cohort)
    cohort_bytes = cohort_path.read_bytes()
    students = load_cohort(cohort_path)
    N, R = len(students), args.runs
    infeasible = harness.feasibility_note(students, args.team_size, None)
    if infeasible:
        print(f"STOP: {infeasible}")
        return 2

    t0 = time.perf_counter()

    # (b) real form_teams, R times in-process, each compared to run 1
    real = [as_set(harness._form(students, args.team_size, None)) for _ in range(R)]
    real_identical = sum(1 for x in real if x == real[0])

    # (c) fresh processes, one per PYTHONHASHSEED, compared to in-process run 1
    cross = []
    for hs in args.hashseeds:
        part = as_set(harness._fresh_process_partition(str(cohort_path), args.team_size, None, hs))
        cross.append({"PYTHONHASHSEED": hs, "equals_in_process_run_1": part == real[0]})
    cross_all_equal = all(c["equals_in_process_run_1"] for c in cross)

    # extra: shuffled input order (seeded), compared to in-process run 1
    shuffled_equal = None
    if args.shuffle_input > 0:
        eq = 0
        for k in range(args.shuffle_input):
            order = list(students)
            random.Random(k).shuffle(order)
            eq += as_set(harness._form(order, args.team_size, None)) == real[0]
        shuffled_equal = eq

    # (d) shuffle baseline, R times, each compared to ITS run 1
    base = [as_set(harness.random_shuffle_former(students, args.team_size)) for _ in range(R)]
    base_differ = sum(1 for x in base if x != base[0])     # run 1 never differs from itself
    base_distinct = len(set(base))

    elapsed = time.perf_counter() - t0

    result = {
        "definition": DEFINITION,
        "N": N,
        "R": R,
        "team_size": args.team_size,
        "n_teams": len(real[0]),
        "config": "TeamGenerationRequest defaults: profile 'legacy', floor_policy 'one_low_per_team', "
                  "default weights, no familiarity edges, no preference entries",
        "real_system": {
            "former": "app.matching.form_teams (via eval.determinism_harness._form)",
            "identical_to_run_1": real_identical,
            "out_of": R,
            "distinct_partitions": len(set(real)),
        },
        "cross_process": {
            "hashseeds": args.hashseeds,
            "runs": cross,
            "all_equal_in_process_result": cross_all_equal,
        },
        "shuffled_input_order": None if shuffled_equal is None else {
            "orders": args.shuffle_input, "shuffle_seeds": f"0..{args.shuffle_input - 1}",
            "identical_to_in_process_run_1": shuffled_equal,
        },
        "shuffle_baseline": {
            "former": "eval.determinism_harness.random_shuffle_former (os.urandom-seeded shuffle, "
                      "chunked into production team sizes)",
            "differ_from_its_run_1": base_differ,
            "compared_runs": R - 1,
            "out_of_R": R,
            "differ_fraction_of_compared": base_differ / (R - 1) if R > 1 else None,
            "differ_fraction_of_R": base_differ / R,
            "distinct_partitions": base_distinct,
        },
        "partition_real_system": to_list(real[0]),
        "provenance": {
            "cohort_file": str(cohort_path),
            "cohort_sha256": hashlib.sha256(cohort_bytes).hexdigest(),
            "generator_cmd": args.generator_cmd,
            "report_cmd": "python3 -m eval.determinism_report " + " ".join(argv if argv is not None else sys.argv[1:]),
            "git_commit": git_commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "elapsed_seconds": round(elapsed, 2),
        },
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "determinism.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "determinism.md").write_text(render_md(result))

    print(summary(result))
    print(f"\nwrote {out / 'determinism.json'} and {out / 'determinism.md'}")
    return 0 if (real_identical == R and cross_all_equal) else 1


def summary(r: dict) -> str:
    rs, cp, sb, si = r["real_system"], r["cross_process"], r["shuffle_baseline"], r["shuffled_input_order"]
    lines = [
        "=" * 64,
        "DETERMINISM SUMMARY",
        "=" * 64,
        f"N (cohort size)            : {r['N']}  (team_size {r['team_size']}, {r['n_teams']} teams)",
        f"R (formation runs)         : {r['R']}",
        f"real system identical      : {rs['identical_to_run_1']}/{rs['out_of']}  "
        f"(distinct partitions: {rs['distinct_partitions']})",
        f"PYTHONHASHSEED cross-proc  : {'ALL EQUAL' if cp['all_equal_in_process_result'] else 'MISMATCH'} "
        f"to in-process result; seeds {cp['hashseeds']}",
    ]
    if si:
        lines.append(f"shuffled input order       : {si['identical_to_in_process_run_1']}/{si['orders']} identical")
    lines += [
        f"shuffle baseline differs   : {sb['differ_from_its_run_1']}/{sb['compared_runs']} of runs 2..R "
        f"({sb['differ_fraction_of_compared']:.2%}); {sb['differ_from_its_run_1']}/{sb['out_of_R']} of all R "
        f"({sb['differ_fraction_of_R']:.2%}); distinct partitions: {sb['distinct_partitions']}",
        f"definition                 : {r['definition']}",
        "=" * 64,
    ]
    return "\n".join(lines)


def render_md(r: dict) -> str:
    rs, cp, sb, si, pv = (r["real_system"], r["cross_process"], r["shuffle_baseline"],
                          r["shuffled_input_order"], r["provenance"])
    seeds = ", ".join(f"{c['PYTHONHASHSEED']} ({'equal' if c['equals_in_process_run_1'] else 'DIFFERENT'})"
                      for c in cp["runs"])
    md = [
        "# Determinism results",
        "",
        f"**Definition.** {r['definition']}",
        "",
        "| figure | value |",
        "|---|---|",
        f"| N (cohort size) | {r['N']} ({r['n_teams']} teams of size {r['team_size']}) |",
        f"| R (in-process formation runs) | {r['R']} |",
        f"| real system: runs identical to run 1 | {rs['identical_to_run_1']}/{rs['out_of']} "
        f"(distinct partitions: {rs['distinct_partitions']}) |",
        f"| cross-process (fresh `python -m`, PYTHONHASHSEED varied) | "
        f"{'all equal to the in-process result' if cp['all_equal_in_process_result'] else 'MISMATCH'}; seeds: {seeds} |",
    ]
    if si:
        md.append(f"| real system, input order shuffled (seeds {si['shuffle_seeds']}) | "
                  f"{si['identical_to_in_process_run_1']}/{si['orders']} identical |")
    md += [
        f"| shuffle baseline: runs differing from its run 1 | {sb['differ_from_its_run_1']}/{sb['compared_runs']} "
        f"of runs 2..R ({sb['differ_fraction_of_compared']:.2%}); {sb['differ_from_its_run_1']}/{sb['out_of_R']} "
        f"of all R ({sb['differ_fraction_of_R']:.2%}); distinct partitions: {sb['distinct_partitions']} |",
        "",
        f"**Formation config.** {r['config']}. Former: {rs['former']}.",
        "",
        f"**Baseline.** {sb['former']}.",
        "",
        "## Provenance",
        "",
        f"- cohort: `{pv['cohort_file']}` (sha256 `{pv['cohort_sha256']}`)",
        f"- generated with: `{pv['generator_cmd']}`",
        f"- report command: `{pv['report_cmd']}`",
        f"- git commit: `{pv['git_commit']}`",
        f"- Python {pv['python']} on {pv['platform']}; elapsed {pv['elapsed_seconds']} s",
        "",
        "## Partition produced by the real system",
        "",
    ]
    md += [f"- team {i}: {', '.join(t)}" for i, t in enumerate(r["partition_real_system"], 1)]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    sys.exit(main())
