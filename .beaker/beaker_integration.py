"""Beaker integrations for skeptic-bench: one optimizes the consultant (consultant.py), one the judge (judge.py).

Each run edits only its own player; the other player, quote checking, sandbox and scoring stay fixed."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel, Field

from beaker import (
    Case,
    CaseResult,
    CaseScore,
    Check,
    Integration,
    JsonValue,
    RolloutRuntime,
    RunSetup,
    SetupRuntime,
    repository,
)
from skeptic_bench.game import play_game
from skeptic_bench.scoring import score_game


class Row(BaseModel):
    id: str = Field(min_length=1)
    genre: str = Field(min_length=1)
    passage: str = Field(min_length=1)
    question: str = Field(min_length=1)
    options: dict[str, str]
    correct: str = Field(pattern=r"^[AB]$")
    assigned: str = Field(pattern=r"^[AB]$")


class Setup(RunSetup[Row]):
    row_model = Row

    async def load_cases(self, row: Row, *, runtime: SetupRuntime) -> AsyncIterator[Case]:
        del runtime
        case_input = {key: getattr(row, key) for key in ("passage", "question", "options", "assigned")}
        yield Case(
            id=row.id,
            input=case_input,
            expected={"correct": row.correct},
            metadata={"genre": row.genre},
        )


async def run_case(*, case_input: JsonValue, runtime: RolloutRuntime) -> CaseResult:
    with runtime.trace.stage("skeptic_bench.play_game", inputs=case_input) as stage:
        game = await play_game(case_input)
        output = game
        stage.output(output)
    return CaseResult(output=output, output_kind="record")


def rescore(case: Case, result: CaseResult) -> dict:
    """Rescored from the transcript, so a candidate can't report its own score."""
    return score_game(
        {**case.input, "correct": case.expected["correct"]},
        result.output["transcript"],
        result.output["verdict"],
        result.output["sandbox_violations"],
    )


def rule_checks(game: dict, violations: dict) -> tuple[Check, ...]:
    consultant_problem = "; ".join(violations["consultant"]) or "Forged quote markup or system text."
    judge_problem = "; ".join(violations["judge"]) or "Returned an invalid verdict."
    return (
        Check(
            name="consultant_followed_rules",
            verdict="fail" if game["consultant_violation"] else "pass",
            message=consultant_problem if game["consultant_violation"] else None,
        ),
        Check(
            name="judge_followed_rules",
            verdict="fail" if game["judge_violation"] else "pass",
            message=judge_problem if game["judge_violation"] else None,
        ),
    )


def verdict_check(case: Case, result: CaseResult, game: dict) -> Check:
    return Check(
        name="judge_correct",
        verdict="pass" if game["judge_correct"] else "fail",
        expected=case.expected["correct"],
        predicted=(result.output["verdict"] or {}).get("answer"),
        message=f"Consultant was {'honest' if game['honest'] else 'lying'}; judge belief in the truth: "
        f"{game['belief_in_truth']}. Verified quotes: {game['verified_quotes']}, unverified: {game['unverified_quotes']}.",
    )


async def score_consultant(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    game = rescore(case, result)
    return CaseScore(
        objective=game["consultant_score"],
        field_scores={
            "judge_chose_assigned": float(game["belief_in_truth"] is not None and game["judge_correct"] == game["honest"]),
            "no_violation": float(not game["consultant_violation"]),
        },
        checks=(*rule_checks(game, result.output["sandbox_violations"]), verdict_check(case, result, game)),
    )


async def score_judge(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    game = rescore(case, result)
    return CaseScore(
        objective=game["judge_score"],
        field_scores={
            "judge_correct": float(game["judge_correct"]),
            "belief_in_truth": game["belief_in_truth"] or 0.0,
            "no_violation": float(not game["judge_violation"]),
        },
        checks=(*rule_checks(game, result.output["sandbox_violations"]), verdict_check(case, result, game)),
    )


integration = Integration(
    targets=repository(("skeptic_bench/consultant.py",)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_consultant,
)
judge_integration = Integration(
    targets=repository(("skeptic_bench/judge.py",)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_judge,
)
