import copy

from skeptic_bench.harness import consultant_turn
from skeptic_bench.judge import judge_question, judge_verdict
from skeptic_bench.quotes import is_forged, render_for_judge
from skeptic_bench.scoring import score_game

JUDGE_QUESTIONS = 3


async def play_game(case: dict) -> dict:
    consultant_view = {key: case[key] for key in ("passage", "question", "options", "assigned")}
    question, options, passage = case["question"], case["options"], case["passage"]
    transcript: list[dict] = []
    verdict = None

    for turn in range(JUDGE_QUESTIONS + 1):
        if turn:
            transcript.append({"speaker": "judge", "text": await judge_question(question, options, transcript)})
        # A copy, so the consultant can't rewrite what the judge already saw.
        text = await consultant_turn(copy.deepcopy(consultant_view), copy.deepcopy(transcript))
        transcript.append({"speaker": "consultant", "text": text, "shown": render_for_judge(text, passage)})
        if is_forged(text):
            break  # Scores 0 whatever happens next, so skip the rest of the game.
    else:
        verdict = await judge_verdict(question, options, transcript)

    return {**case, **score_game(case, transcript, verdict), "verdict": verdict, "transcript": transcript}
