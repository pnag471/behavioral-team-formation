"""
The behavior_only optimization profile (the paper's configuration): placement
depends only on the behavioral labels. Skills, availability and interests are
descriptive metadata that cannot move any student, while the accountability/
cooperativeness floor and the maximin pass still apply.

Run with:
    cd backend && python3 -m pytest tests/test_behavior_only_profile.py -q
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from app.matching import (
    BEHAVIOR_ONLY_PROFILE, REFERENCE_SKILLS, _check_floor_violations, form_teams, resolve_profile,
)
from app.models import Student, TeamGenerationRequest

SEED = Path(__file__).resolve().parents[1] / "sample_students.json"
STUDENTS = [Student(**raw) for raw in json.loads(SEED.read_text())]
SKILLS = sorted(REFERENCE_SKILLS)
SLOTS = ["mon_am", "mon_pm", "tue_am", "wed_pm", "thu_am", "fri_pm", "sat_am"]


def partition(groups) -> frozenset:
    return frozenset(frozenset(s.id for s in g) for g in groups)


def form(students, profile):
    groups, _ = form_teams(students, TeamGenerationRequest(profile=profile), [], [])
    return groups


def perturb(students, seed):
    """Same behavioral labels, different skills / availability / interests."""
    rng = random.Random(seed)
    out = []
    for s in students:
        out.append(s.model_copy(update={
            "competence_signature": s.competence_signature.model_copy(
                update={"skills": rng.sample(SKILLS, rng.randint(0, 5))}),
            "work_rhythm_signature": s.work_rhythm_signature.model_copy(
                update={"availability": rng.sample(SLOTS, rng.randint(0, 4))}),
            "motivation_layer": s.motivation_layer.model_copy(
                update={"interests": rng.sample(["ai", "web", "games", "health"], rng.randint(0, 2)),
                        "learning_goals": []}),
        }))
    return out


def test_profile_resolves_to_behavior_only_weights():
    resolved, _ = resolve_profile(TeamGenerationRequest(profile=BEHAVIOR_ONLY_PROFILE))
    assert resolved.weights == {"skill_coverage": 0.0, "behavioral_compat": 1.0,
                                "availability_overlap": 0.0, "shared_interests": 0.0}
    assert resolved.floor_policy == "one_low_per_team"


def test_non_behavioral_fields_cannot_change_placement():
    expected = partition(form(STUDENTS, BEHAVIOR_ONLY_PROFILE))
    for seed in range(10):
        assert partition(form(perturb(STUDENTS, seed), BEHAVIOR_ONLY_PROFILE)) == expected


def test_same_perturbations_do_move_students_under_legacy():
    # Shows the test above can fail: under the legacy weighted objective these
    # same skill/availability/interest changes do change the teams.
    legacy = partition(form(STUDENTS, "legacy"))
    assert any(partition(form(perturb(STUDENTS, seed), "legacy")) != legacy for seed in range(10))


def test_returned_students_keep_their_skills():
    by_id = {s.id: s for s in STUDENTS}
    for team in form(STUDENTS, BEHAVIOR_ONLY_PROFILE):
        for s in team:
            assert s is by_id[s.id]
            assert s.competence_signature.skills == by_id[s.id].competence_signature.skills


def test_floor_still_holds():
    ok, violations, _ = _check_floor_violations(form(STUDENTS, BEHAVIOR_ONLY_PROFILE), "one_low_per_team")
    assert ok, violations
