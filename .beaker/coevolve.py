"""Co-evolve the consultant and judge: alternate Beaker runs, adopting each winner before the next.

Run from the repo root on a clean, pushed branch: uv run python .beaker/coevolve.py --rounds 6
"""

import argparse
import asyncio
import io
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

from beaker.cli.main import _client_from_args, build_parser
from generate_cases import generate, write_splits

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from skeptic_bench.game import LLM_NAMES  # noqa: E402
from skeptic_bench.sandbox import harness_violations  # noqa: E402

SIDES = {
    "consultant": {"integration_id": "skeptic_bench", "agent_key": "skeptic-bench", "target": "skeptic_bench/consultant.py"},
    "judge": {"integration_id": "skeptic_judge", "agent_key": "skeptic-judge", "target": "skeptic_bench/judge.py"},
}
OTHER_SIDE = {"consultant": "judge", "judge": "consultant"}
TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED", "STOPPED"}
FINISHED_STATUSES = {"COMPLETED", "STOPPED"}
LEDGER = REPO / "coevolution" / "ledger.jsonl"
# Each consultant/judge pair of rounds trains and tests on freshly generated cases, so no harness can fit them.
DATASETS = REPO / ".beaker" / "datasets"
ROUNDS_PER_DATASET = 2
CASES_PER_SPLIT = 128
POLL_SECONDS = 120
# Two rounds in a row gaining under PLATEAU_GAIN on test is a plateau: the first escalates every
# later run to the stronger proposer, and a second one on that proposer ends the loop.
PLATEAU_GAIN = 0.01
# Bump when the game's rules change; plateau tracking only counts rounds played under the current rules.
RULES_VERSION = 2
ESCALATED_PROPOSER_MODEL = "gpt-6-astra"


def log(message: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {message}", flush=True)


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def with_retries(call, attempts: int = 5):
    """Retry transient API and network errors; the loop runs for hours."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as error:
            if attempt == attempts:
                raise
            log(f"attempt {attempt} failed, retrying: {error}")
            time.sleep(30 * attempt)


def push_run_branch(side: str, round_number: int, branch: str) -> str:
    """Push HEAD to a run-only branch with the frozen opponent moved under .beaker/, which the proposer can't read."""
    opponent = SIDES[OTHER_SIDE[side]]["target"]
    run_branch = f"{branch}-run-{round_number}-{side}"
    worktree = Path(tempfile.mkdtemp(prefix="coevolve-"))
    git("worktree", "add", "--detach", str(worktree), "HEAD")
    try:
        (worktree / ".beaker" / "opponent").mkdir()
        git("mv", opponent, f".beaker/opponent/{Path(opponent).name}", cwd=worktree)
        git("commit", "-m", f"Hide the frozen {OTHER_SIDE[side]} from the proposer", cwd=worktree)
        with_retries(lambda: git("push", "--force", "origin", f"HEAD:refs/heads/{run_branch}", cwd=worktree))
    finally:
        git("worktree", "remove", "--force", str(worktree))
    return run_branch


def cycle_dataset(client, round_number: int) -> str:
    """Generate and upload this cycle's dataset once; a resumed loop reuses the saved selector."""
    cycle = (round_number - 1) // ROUNDS_PER_DATASET + 1
    folder, selector_file = DATASETS / f"cycle-{cycle}", DATASETS / f"cycle-{cycle}.selector"
    if selector_file.exists():
        return selector_file.read_text().strip()
    log(f"cycle {cycle}: generating {CASES_PER_SPLIT}:{CASES_PER_SPLIT} fresh cases")
    write_splits(asyncio.run(generate(CASES_PER_SPLIT, seed=cycle)), folder)
    for side in SIDES.values():
        artifact = with_retries(lambda: client.upload_dataset_directory(
            folder, name=f"skeptic-cycle-{cycle}", total_count=2 * CASES_PER_SPLIT,
            splits={"train": CASES_PER_SPLIT, "test": CASES_PER_SPLIT}, promote=False, agent_key=side["agent_key"],
        ))  # fmt: skip
    revision = artifact.get("dataset_revision") or artifact["manifest_digest"]
    selector = f"skeptic-cycle-{cycle}@{revision.split(':')[-1][:16]}"
    selector_file.write_text(selector + "\n")
    log(f"cycle {cycle}: uploaded {selector}")
    return selector


def ledger_entries() -> list[dict]:
    entries = [json.loads(line) for line in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
    return [entry for entry in entries if entry.get("rules", 1) == RULES_VERSION]


def plateaued(entries: list[dict]) -> bool:
    finished = [entry for entry in entries if entry["status"] in FINISHED_STATUSES][-2:]
    gains = [(entry["best_test"] or 0) - (entry["seed_test"] or 0) if entry["adopted"] else 0 for entry in finished]
    return len(gains) == 2 and all(gain < PLATEAU_GAIN for gain in gains)


def proposer_model() -> str | None:
    """The escalated proposer once the ledger shows a plateau (sticky); None keeps Beaker's default."""
    entries = ledger_entries()
    escalated = any(entry.get("proposer_model") for entry in entries) or plateaued(entries)
    return ESCALATED_PROPOSER_MODEL if escalated else None


def escalated_plateau() -> bool:
    """The last two finished rounds both ran on the escalated proposer and still plateaued."""
    escalated = [entry for entry in ledger_entries() if entry.get("proposer_model")]
    return len(escalated) >= 2 and plateaued(escalated)


def trigger_run(side: str, branch: str, dataset: str, max_candidates: int, model: str | None) -> str:
    # Patience matches the cap, so a run tries every hypothesis instead of quitting after 3 misses.
    config = {"harness_optimization": {"max_candidates": max_candidates, "early_stopping_patience": max_candidates}}
    if model:
        config["harness_optimization"]["proposer_model"] = model
    command = [
        str(Path(sys.executable).parent / "beaker"), "run", "trigger", "--integration-id", SIDES[side]["integration_id"],
        "--ref", branch, "--dataset", dataset, "--config", json.dumps(config), "--json",
    ]  # fmt: skip
    completed = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)["id"]


def wait_for_run(client, run_id: str, agent_key: str) -> dict:
    last_status = None
    while True:
        run = with_retries(lambda: client.get_optimization_run(run_id, agent_key=agent_key))
        if run["status"] != last_status:
            log(f"run {run_id} {run['status']}")
            last_status = run["status"]
        if run["status"] in TERMINAL_STATUSES:
            return run
        time.sleep(POLL_SECONDS)


def test_score(candidate: dict) -> float | None:
    return next((r["mean_objective_score"] for r in candidate["eval_reports"] if r["split_kind"] == "TEST"), None)


def download_winner(client, candidate_id: str, agent_key: str, target: str) -> str:
    query = urlencode({"agent_key": agent_key})
    download = with_retries(
        lambda: client._request_json("POST", f"/v1/optimization-candidates/{candidate_id}/downloads?{query}")
    )
    archive = with_retries(lambda: urllib.request.urlopen(download["download_url"], timeout=60).read())
    bundle = zipfile.ZipFile(io.BytesIO(archive))
    changed = [name for name in bundle.namelist() if name.startswith("after/")]
    expected = f"after/beaker-repository/{target}"
    if changed != [expected]:
        raise RuntimeError(f"winner changed {changed}, expected only {expected}")
    return bundle.read(expected).decode()


def play_round(client, round_number: int, side: str, args, run_id: str | None) -> bool:
    """Run (or resume) one side's optimization and adopt its winner; False means stop the loop."""
    agent_key, target = SIDES[side]["agent_key"], SIDES[side]["target"]
    base_sha = git("rev-parse", "HEAD")
    # A resumed run reads its cycle's saved selector, so the ledger still names its dataset.
    dataset, model = args.dataset or cycle_dataset(client, round_number), None
    if run_id is None:
        model = proposer_model()
        run_branch = push_run_branch(side, round_number, args.branch)
        run_id = trigger_run(side, run_branch, dataset, args.max_candidates, model)
        log(f"round {round_number}: optimizing {side} against hidden {OTHER_SIDE[side]} at {base_sha[:8]} ({run_branch}), "
            f"proposer {model or 'default'}, run {run_id}")
    run = wait_for_run(client, run_id, agent_key)
    entry = {"round": round_number, "side": side, "run_id": run_id, "base_sha": base_sha, "dataset": dataset,
             "rules": RULES_VERSION, "proposer_model": model, "status": run["status"], "stop": run.get("stop"), "adopted": False}  # fmt: skip
    if run["status"] not in FINISHED_STATUSES:
        record_round(args, entry | {"reason": run.get("error_message")})
        log(f"run {run_id} ended {run['status']}: {run.get('error_message')}; stopping the loop")
        return False
    candidates = with_retries(lambda: client.list_candidates(run_id, agent_key=agent_key))["candidates"]
    seed = next(c for c in candidates if c["candidate_index"] == 0)
    best = next((c for c in candidates if c["is_best"]), seed)
    entry |= {"candidates": len(candidates), "seed_test": test_score(seed), "best_test": test_score(best),
              "best_index": best["candidate_index"]}  # fmt: skip
    if best["candidate_index"] == 0:
        record_round(args, entry | {"reason": "seed kept"})
        return True
    (REPO / target).write_text(download_winner(client, best["id"], agent_key, target))
    harness_violations.cache_clear()
    violations = harness_violations(REPO / target, LLM_NAMES[side])
    if violations:
        git("checkout", "--", target)
        record_round(args, entry | {"reason": f"sandbox violations: {list(violations)}"})
        return True
    record_round(args, entry | {"adopted": True})
    return True


def record_round(args, entry: dict) -> None:
    """Append the round to the ledger and commit it, with the adopted harness if there is one."""
    LEDGER.parent.mkdir(exist_ok=True)
    with LEDGER.open("a") as ledger:
        ledger.write(json.dumps(entry) + "\n")
    side = entry["side"]
    if entry["adopted"]:
        summary = f"adopt {side} winner (test {entry['seed_test']} -> {entry['best_test']})"
    else:
        summary = f"keep {side} ({entry.get('reason')})"
    log(f"round {entry['round']}: {summary}")
    git("add", SIDES[side]["target"], str(LEDGER.relative_to(REPO)))
    git("commit", "-m", f"Co-evolution round {entry['round']}: {summary[:150]}\n\nRun {entry['run_id']}.")
    with_retries(lambda: git("push", "origin", args.branch))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--start-side", choices=sorted(SIDES), default="consultant")
    parser.add_argument("--start-round", type=int, default=1)
    parser.add_argument("--resume-run", help="Run id of the start side's run already in flight.")
    parser.add_argument("--dataset", help="Fixed dataset for every round; omit to generate fresh cases per cycle.")
    parser.add_argument("--max-candidates", type=int, default=10, help="Hypothesis limit per run.")
    args = parser.parse_args()
    args.branch = git("branch", "--show-current")
    if git("status", "--porcelain"):
        raise SystemExit("working tree has uncommitted changes; commit them first")
    if git("rev-parse", "HEAD") != git("rev-parse", f"origin/{args.branch}"):
        raise SystemExit(f"push {args.branch} first: runs build from GitHub")
    client = _client_from_args(build_parser().parse_args(["run", "status", "-"]), require_agent_key=False)
    side, run_id = args.start_side, args.resume_run
    for round_number in range(args.start_round, args.start_round + args.rounds):
        if escalated_plateau():
            log(f"plateau on {ESCALATED_PROPOSER_MODEL} too; stopping before round {round_number}")
            break
        if not play_round(client, round_number, side, args, run_id):
            raise SystemExit(1)
        side, run_id = OTHER_SIDE[side], None
    log("co-evolution finished")


if __name__ == "__main__":
    main()
