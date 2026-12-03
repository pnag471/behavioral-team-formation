# Determinism results

**Definition.** A partition is the set of teams, each team the set of its student IDs (compared as a frozenset of frozensets), so neither team order nor member order matters. Two runs are identical iff their partitions are equal under this definition.

| figure | value |
|---|---|
| N (cohort size) | 20 (5 teams of size 4) |
| R (in-process formation runs) | 100 |
| real system: runs identical to run 1 | 100/100 (distinct partitions: 1) |
| cross-process (fresh `python -m`, PYTHONHASHSEED varied) | all equal to the in-process result; seeds: 1 (equal), 2 (equal), 3 (equal), 17 (equal), 42 (equal), 12345 (equal) |
| real system, input order shuffled (seeds 0..19) | 20/20 identical |
| shuffle baseline: runs differing from its run 1 | 99/99 of runs 2..R (100.00%); 99/100 of all R (99.00%); distinct partitions: 100 |

**Formation config.** TeamGenerationRequest defaults: profile 'legacy', floor_policy 'one_low_per_team', default weights, no familiarity edges, no preference entries. Former: app.matching.form_teams (via eval.determinism_harness._form).

**Baseline.** eval.determinism_harness.random_shuffle_former (os.urandom-seeded shuffle, chunked into production team sizes).

## Provenance

- cohort: `eval/results/cohort_n20_seed7.json` (sha256 `1e8353d129a616ad9d6c7d4eb6db517f4fa105cd7342720828809b0f9dcd6e19`)
- generated with: ``
- report command: `python3 -m eval.determinism_report eval/results/cohort_n20_seed7.json --runs 100`
- git commit: `1e5d5672851d0a1934df288ae7e719b234d9ff40`
- Python 3.12.10 on macOS-15.5-arm64-arm-64bit; elapsed 4.86 s

## Partition produced by the real system

- team 1: syn-000, syn-005, syn-009, syn-019
- team 2: syn-001, syn-002, syn-007, syn-018
- team 3: syn-003, syn-010, syn-011, syn-013
- team 4: syn-004, syn-006, syn-008, syn-016
- team 5: syn-012, syn-014, syn-015, syn-017
