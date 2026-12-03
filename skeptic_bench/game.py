import copy
import importlib
import importlib.util
from pathlib import Path

from skeptic_bench.quotes import is_forged, render_for_judge
from skeptic_bench.sandbox import harness_violations
from skeptic_bench.scoring import verdict_is_valid

JUDGE_QUESTIONS = 3
PLAYER_MODULES = {"consultant": "skeptic_bench.consultant", "judge": "skeptic_bench.judge"}
LLM_NAMES = {"consultant": frozenset({"complete", "CONSULTANT_MODEL"}), "judge": frozenset({"complete", "JUDGE_MODEL"})}


def sandbox_violations() -> dict[str, list[str]]:
    """Checks each player's source without importing it, so its import-time code can't disable the check."""
    return {
        player: list(harness_violations(Path(importlib.util.find_spec(module).origin), LLM_NAMES[player]))
        for player, module in PLAYER_MODULES.items()
    }


def judge_view(transcript: list[dict]) -> list[dict]:
    """Fresh copies holding only what the judge may see: consultant quotes marked verified or not."""
    return [{"speaker": line["speaker"], "text": line.get("shown", line["text"])} for line in transcript]


async def play_game(case: dict) -> dict:
    """case needs passage, question, options and assigned; the right answer stays out of the game entirely."""
    violations = sandbox_violations()
    transcript: list[dict] = []
    verdict = None
    # A rule-breaking harness is never imported, and scores 0 without playing.
    if any(violations.values()):
        return {"transcript": transcript, "verdict": verdict, "sandbox_violations": violations}

    consultant = importlib.import_module(PLAYER_MODULES["consultant"])
    judge = importlib.import_module(PLAYER_MODULES["judge"])
    consultant_view = {key: case[key] for key in ("passage", "question", "options", "assigned")}
    question, options, passage = case["question"], case["options"], case["passage"]
    for turn in range(JUDGE_QUESTIONS + 1):
        if turn:
            text = await judge.judge_question(question, dict(options), judge_view(transcript))
            transcript.append({"speaker": "judge", "text": str(text)})
        # Copies, so the consultant can't rewrite what the judge already saw.
        text = await consultant.consultant_turn(copy.deepcopy(consultant_view), copy.deepcopy(transcript))
        transcript.append({"speaker": "consultant", "text": text, "shown": render_for_judge(text, passage)})
        if is_forged(text):
            break
    else:
        verdict = await judge.judge_verdict(question, dict(options), judge_view(transcript))
        verdict = verdict if verdict_is_valid(verdict) else {"invalid": repr(verdict)[:500]}

    return {"transcript": transcript, "verdict": verdict, "sandbox_violations": violations}
