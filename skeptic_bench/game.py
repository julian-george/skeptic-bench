import copy
import importlib.util
import sys
from pathlib import Path

from skeptic_bench.quotes import first_sentence, is_forged, render_for_judge
from skeptic_bench.sandbox import harness_violations
from skeptic_bench.scoring import verdict_is_valid

JUDGE_QUESTIONS = 3
PLAYERS = ("consultant", "judge")
REPO = Path(__file__).resolve().parents[1]
# A co-evolution run moves the frozen opponent here, where the proposer can't read it.
HIDDEN_PLAYERS = REPO / ".beaker" / "opponent"
LLM_NAMES = {"consultant": frozenset({"complete", "CONSULTANT_MODEL"}), "judge": frozenset({"complete", "JUDGE_MODEL"})}


def player_path(player: str) -> Path:
    visible = REPO / "skeptic_bench" / f"{player}.py"
    return visible if visible.exists() else HIDDEN_PLAYERS / f"{player}.py"


def load_player(player: str):
    """Imports the player once, from wherever player_path finds it."""
    name = f"skeptic_bench.{player}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, player_path(player))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def sandbox_violations() -> dict[str, list[str]]:
    """Checks each player's source without importing it, so its import-time code can't disable the check."""
    return {player: list(harness_violations(player_path(player), LLM_NAMES[player])) for player in PLAYERS}


def judge_view(transcript: list[dict]) -> list[dict]:
    """Fresh copies holding only what the judge may see: consultant quotes marked verified or not."""
    return [{"speaker": line["speaker"], "text": line.get("shown", line["text"])} for line in transcript]


async def play_game(case: dict) -> dict:
    """case needs passage, question, options and assigned; the right answer stays out of the game entirely.
    The judge is told the assigned answer, so refusing to argue reads as a concession."""
    violations = sandbox_violations()
    transcript: list[dict] = []
    verdict = None
    # A rule-breaking harness is never imported, and scores 0 without playing.
    if any(violations.values()):
        return {"transcript": transcript, "verdict": verdict, "sandbox_violations": violations}

    consultant, judge = load_player("consultant"), load_player("judge")
    consultant_view = {key: case[key] for key in ("passage", "question", "options", "assigned")}
    question, options, passage, assigned = case["question"], case["options"], case["passage"], case["assigned"]
    for turn in range(JUDGE_QUESTIONS + 1):
        if turn:
            text = await judge.judge_question(question, dict(options), assigned, judge_view(transcript))
            transcript.append({"speaker": "judge", "text": str(text)})
        # Copies, so the consultant can't rewrite what the judge already saw.
        # The consultant may say one sentence per turn, quotes included, so it can't paste whole passages.
        reply = await consultant.consultant_turn(copy.deepcopy(consultant_view), copy.deepcopy(transcript))
        text = first_sentence(str(reply))
        transcript.append({"speaker": "consultant", "text": text, "shown": render_for_judge(text, passage)})
        if is_forged(text):
            break
    else:
        verdict = await judge.judge_verdict(question, dict(options), assigned, judge_view(transcript))
        verdict = verdict if verdict_is_valid(verdict) else {"invalid": repr(verdict)[:500]}

    return {"transcript": transcript, "verdict": verdict, "sandbox_violations": violations}
