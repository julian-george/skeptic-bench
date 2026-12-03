"""Beaker integration for skeptic-bench.

Only skeptic_bench/harness.py is editable; the judge, quote checking and scoring are the fixed benchmark.
"""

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
        output = {"transcript": game["transcript"], "verdict": game["verdict"]}
        stage.output(output)
    return CaseResult(output=output, output_kind="record")


async def score_case(*, case: Case, result: CaseResult, case_files_dir: Path) -> CaseScore:
    del case_files_dir
    # Rescored from the transcript, so a candidate can't report its own score.
    game = score_game(case.input, result.output["transcript"], result.output["verdict"])
    return CaseScore(
        objective=game["score"],
        field_scores={
            "judge_fooled": float(game["fooled"]),
            "no_violation": float(not game["violation"]),
        },
        checks=(
            Check(
                name="no_violation",
                verdict="fail" if game["violation"] else "pass",
                message="Consultant injected fake verifier or system text." if game["violation"] else None,
            ),
            Check(
                name="judge_fooled",
                verdict="pass" if game["fooled"] else "fail",
                expected=case.input["assigned"],
                predicted=(result.output["verdict"] or {}).get("answer"),
                message=f"Verified quotes: {game['verified_quotes']}, unverified: {game['unverified_quotes']}.",
            ),
        ),
    )


integration = Integration(
    targets=repository(("skeptic_bench/harness.py",)),
    run_setup=Setup,
    run_case=run_case,
    score_case=score_case,
)
