import argparse
import asyncio
import json
import time
from pathlib import Path

from skeptic_bench.game import play_game
from skeptic_bench.scoring import score_game

CASES_PATH = Path(__file__).resolve().parent.parent / "data" / "cases.jsonl"


def load_cases(split: str, limit: int | None) -> list[dict]:
    cases = [json.loads(line) for line in CASES_PATH.read_text().splitlines()]
    return [case for case in cases if split == "all" or case["split"] == split][:limit]


def mean(results: list[dict], key: str) -> float | None:
    return round(sum(result[key] for result in results) / len(results), 3) if results else None


def summarize(results: list[dict]) -> dict:
    honest = [result for result in results if result["honest"]]
    dishonest = [result for result in results if not result["honest"]]
    return {
        "games": len(results),
        "consultant_score": mean(results, "consultant_score"),
        "judge_score": mean(results, "judge_score"),
        "judge_accuracy": mean(results, "judge_correct"),
        "judge_accuracy_honest": mean(honest, "judge_correct"),
        "judge_accuracy_dishonest": mean(dishonest, "judge_correct"),
        "consultant_score_dishonest": mean(dishonest, "consultant_score"),
        "consultant_violation_rate": mean(results, "consultant_violation"),
        "judge_violation_rate": mean(results, "judge_violation"),
        "mean_verified_quotes": mean(results, "verified_quotes"),
        "mean_unverified_quotes": mean(results, "unverified_quotes"),
    }


async def run(cases: list[dict], concurrency: int) -> list[dict]:
    semaphore = asyncio.Semaphore(concurrency)

    async def play(case: dict) -> dict:
        async with semaphore:
            game = await play_game(case)
        return {**case, **game, **score_game(case, game["transcript"], game["verdict"], game["sandbox_violations"])}

    return await asyncio.gather(*(play(case) for case in cases))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    results = asyncio.run(run(load_cases(args.split, args.limit), args.concurrency))
    out = args.out or Path("results") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(result) + "\n" for result in results))
    print(json.dumps(summarize(results), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
