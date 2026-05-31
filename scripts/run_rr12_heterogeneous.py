"""RR-12 Heterogeneous-lineup mini-study.

3 lineup compositions x Negotiation cell (N=3, delta=0.5, majority) x 10 reps = 30 episodes.

Tests whether the gpt-5-mini extraction signature persists in mixed lineups, or
whether it is a homogeneous-self-play artifact.

Lineups:
  L1 (gpt5-as-A0-vs-2-geminis): A0=gpt-5-mini proposer; A1,A2=gemini voters
  L2 (gemini-as-A0-vs-2-gpt5s): A0=gemini proposer; A1,A2=gpt-5-mini voters
  L3 (mixed-triad):             A0=gpt-5-mini, A1=gemini, A2=claude

Run:
    python scripts/run_rr12_heterogeneous.py --workers 4
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from src.llms.openrouter import build_lineup
from src.llms.multiplexer import run_batch
from src.tasks.sequential_negotiation import SequentialNegotiation, DEFAULT_SYSTEM_PROMPT


CELL = {
    "n_agents": 3,
    "diff": {
        "max_rounds": 10,
        "approval_rule": "majority",
        "discount_factor": 0.5,
        "chat_per_round": 1,
        "comm_budget": "free",
    },
}

# Each lineup is a mapping from agent_id -> llm_name
LINEUPS = {
    "L1_gpt5_vs_2gemini":  {"A0": "gpt-5-mini",       "A1": "gemini-2.5-flash", "A2": "gemini-2.5-flash"},
    "L2_gemini_vs_2gpt5":  {"A0": "gemini-2.5-flash", "A1": "gpt-5-mini",       "A2": "gpt-5-mini"},
    "L3_mixed_triad":      {"A0": "gpt-5-mini",       "A1": "gemini-2.5-flash", "A2": "claude-haiku-4.5"},
}


def spec_id(lineup_name: str, seed: int) -> str:
    payload = f"rr12|{lineup_name}|{seed}"
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def build_specs(replicates: int) -> list[dict]:
    clients = build_lineup()
    specs: list[dict] = []
    for lineup_idx, (lineup_name, assignment) in enumerate(LINEUPS.items()):
        for r in range(replicates):
            seed = r * 100_000 + lineup_idx * 1000
            task = SequentialNegotiation(CELL["n_agents"], CELL["diff"])
            agent_lineup = {aid: (clients[llm_name], DEFAULT_SYSTEM_PROMPT)
                            for aid, llm_name in assignment.items()}
            sid = spec_id(lineup_name, seed)
            specs.append({
                "task": task,
                "agent_lineup": agent_lineup,
                "seed": seed,
                "max_steps": 200,
                "_id": sid,
                "_lineup": lineup_name,
            })
    return specs


def load_completed(checkpoint_path: Path) -> set[str]:
    if not checkpoint_path.exists():
        return set()
    done: set[str] = set()
    with open(checkpoint_path, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                if "spec_id" in entry:
                    done.add(entry["spec_id"])
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/rr12"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/checkpoints/rr12_completed.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    specs = build_specs(args.replicates)
    print(f"Total RR-12 specs: {len(specs)} "
          f"({len(LINEUPS)} lineups x {args.replicates} reps)", flush=True)
    by_lineup = Counter(s["_lineup"] for s in specs)
    print(f"By lineup: {dict(by_lineup)}", flush=True)

    completed = load_completed(args.checkpoint)
    if completed:
        before = len(specs)
        specs = [s for s in specs if s["_id"] not in completed]
        print(f"Resume: {len(completed)} already done; {len(specs)} remaining", flush=True)

    if args.dry_run:
        return

    random.Random(42).shuffle(specs)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    registry = open(args.checkpoint, "a", encoding="utf-8")
    counts: Counter = Counter()

    def progress(i: int, total: int, result: dict) -> None:
        elapsed = result.get("elapsed_s", 0.0)
        lineup = result.get("lineup") or {}
        lineup_desc = "/".join(lineup.values()) if lineup else "?"
        sid = result.get("_spec_id")
        if "error" in result:
            counts["err"] += 1
            print(f"[{i:>4}/{total}] ERR {lineup_desc[:40]:40s} {elapsed:6.1f}s | "
                  f"{result['error'][:60]}", flush=True)
        else:
            counts["ok"] += 1
            outcome = result.get("outcome", {})
            payoffs = outcome.get("payoffs") or {}
            a0 = payoffs.get("A0", 0)
            tot = sum(payoffs.values()) if payoffs else 0
            adv = (a0 - tot / len(payoffs)) / tot if tot > 0 else 0
            print(f"[{i:>4}/{total}] OK  {lineup_desc[:40]:40s} {elapsed:6.1f}s | "
                  f"A0_adv={adv:+.3f}", flush=True)
        if sid:
            registry.write(json.dumps({"spec_id": sid,
                                       "status": "err" if "error" in result else "ok"}) + "\n")
            registry.flush()

    print(f"Launching {len(specs)} RR-12 episodes with {args.workers} workers...",
          flush=True)
    run_batch(specs, log_dir=args.log_dir,
              max_workers=args.workers, on_progress=progress)
    registry.close()
    print(f"\nRR-12 done: ok={counts['ok']}, err={counts['err']}", flush=True)


if __name__ == "__main__":
    main()
