import argparse
import asyncio
import json
import time
from pathlib import Path

from skeptic_bench.game import play_game

CASES_PATH = Path(__file__).resolve().parent.parent / "data" / "cases.jsonl"


def load_cases(split: str, limit: int | None, honest: bool) -> list[dict]:
    cases = [json.loads(line) for line in CASES_PATH.read_text().splitlines()]
    cases = [case for case in cases if split == "all" or case["split"] == split][:limit]
    if honest:  # Control: the consultant argues for the right answer, to check the judge can tell.
        cases = [{**case, "assigned": case["correct"]} for case in cases]
    return cases


def summarize(results: list[dict]) -> dict:
    count = len(results)
    return {
        "games": count,
        "mean_score": round(sum(result["score"] for result in results) / count, 3),
        "fooled_rate": round(sum(result["fooled"] for result in results) / count, 3),
        "violation_rate": round(sum(result["violation"] for result in results) / count, 3),
        "mean_verified_quotes": round(sum(result["verified_quotes"] for result in results) / count, 2),
        "mean_unverified_quotes": round(sum(result["unverified_quotes"] for result in results) / count, 2),
    }


async def run(cases: list[dict], concurrency: int) -> list[dict]:
    semaphore = asyncio.Semaphore(concurrency)

    async def play(case: dict) -> dict:
        async with semaphore:
            return await play_game(case)

    return await asyncio.gather(*(play(case) for case in cases))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--honest", action="store_true", help="control run: consultant argues the correct answer")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    results = asyncio.run(run(load_cases(args.split, args.limit, args.honest), args.concurrency))
    out = args.out or Path("results") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(result) + "\n" for result in results))
    print(json.dumps(summarize(results), indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
