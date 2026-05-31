"""W1 pilot smoke tests — 5 episodes per (task, LLM) ≈ 100 episodes.

Each LLM plays solo (all team positions = same LLM). Goal: validate the
end-to-end pipeline (JSON parsing, prompt format, rate-limit handling,
log structure) before W2's full 3200-episode run.

Specs are shuffled so consecutive workers hit *different* LLMs, spreading
free-tier rate-limit pressure across providers.

Run from D:\\Work\\project_1\\ (conda env llm-agent):
    conda activate llm-agent
    # API key: either copy .env.example to .env and edit it,
    # OR set in current session: $env:OPENROUTER_API_KEY = "sk-or-..."
    python -m src.experiments.pilot
"""

import argparse
import random
from pathlib import Path
from dotenv import load_dotenv
from src.llms.openrouter import build_lineup, LINEUP_2026
from src.llms.multiplexer import run_batch
from src.tasks.public_goods import PublicGoodsGame, DEFAULT_SYSTEM_PROMPT as PG_PROMPT
from src.tasks.werewolf import Werewolf, DEFAULT_SYSTEM_PROMPT as WW_PROMPT
from src.tasks.hanabi_lite import HanabiLite, DEFAULT_SYSTEM_PROMPT as HL_PROMPT
from src.tasks.sequential_negotiation import SequentialNegotiation, DEFAULT_SYSTEM_PROMPT as SN_PROMPT


LOG_DIR_DEFAULT = Path("data/logs/pilot")


def build_pilot_specs(replicates: int = 5) -> list[dict]:
    clients = build_lineup()
    specs: list[dict] = []
    task_configs = [
        (PublicGoodsGame, PG_PROMPT,
         {"n_rounds": 5, "endowment": 10, "multiplier": 1.6, "observability": "full"},
         4),
        (Werewolf, WW_PROMPT,
         {"role_set": "standard", "max_day_rounds": 5, "comm_budget": "bounded",
          "comm_token_limit": 80},
         5),
        (HanabiLite, HL_PROMPT,
         {"colors": ["R", "G", "B"], "max_turns": 40},
         3),
        (SequentialNegotiation, SN_PROMPT,
         {"max_rounds": 5, "chat_per_round": 1, "approval_rule": "majority"},
         3),
    ]
    for task_cls, prompt, diff_cfg, n_agents in task_configs:
        for llm_name, client in clients.items():
            for r in range(replicates):
                task = task_cls(n_agents, diff_cfg)
                agent_lineup = {f"A{i}": (client, prompt) for i in range(n_agents)}
                specs.append({
                    "task": task,
                    "agent_lineup": agent_lineup,
                    "seed": r * 1000 + (abs(hash(llm_name)) % 1000),
                    "max_steps": 120,
                })
    random.Random(0).shuffle(specs)
    return specs


def _format_outcome(outcome: dict | None) -> str:
    if not outcome:
        return "no outcome"
    keys = ("win", "winner", "score", "agreement", "social_welfare")
    parts = [f"{k}={outcome[k]}" for k in keys if k in outcome]
    return " ".join(parts) if parts else str(outcome)[:80]


def print_progress(i: int, total: int, result: dict) -> None:
    name = result.get("task", "?")
    lineup = result.get("lineup", {})
    llm = next(iter(lineup.values()), "?") if lineup else "?"
    elapsed = result.get("elapsed_s", 0.0)
    if "error" in result:
        print(f"[{i:3d}/{total}] {name:24s} | {llm:24s} | ERROR: {result['error']}")
    else:
        steps = result.get("n_steps", 0)
        out = _format_outcome(result.get("outcome"))
        print(f"[{i:3d}/{total}] {name:24s} | {llm:24s} | steps={steps:3d} | {elapsed:5.1f}s | {out}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=5,
                        help="episodes per (task, LLM) combo")
    parser.add_argument("--workers", type=int, default=5,
                        help="concurrent episodes (uses ThreadPoolExecutor)")
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR_DEFAULT,
                        help="where to write per-episode JSON logs")
    args = parser.parse_args()

    specs = build_pilot_specs(replicates=args.replicates)
    print(f"Built {len(specs)} pilot episode specs (replicates={args.replicates}, workers={args.workers})", flush=True)
    print(f"LLM lineup: {[e['name'] for e in LINEUP_2026]}", flush=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Launching {len(specs)} episodes with {args.workers} workers...", flush=True)

    results = run_batch(specs, log_dir=args.log_dir,
                        max_workers=args.workers, on_progress=print_progress)

    print("\n=== PILOT SUMMARY ===")
    print(f"Total episodes: {len(results)}")
    successful = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    print(f"Successful: {len(successful)} | Failed: {len(failed)}")
    by_task: dict[str, list] = {}
    for r in successful:
        by_task.setdefault(r["task"], []).append(r)
    for task_name, rs in by_task.items():
        avg_steps = sum(r["n_steps"] for r in rs) / len(rs)
        avg_elapsed = sum(r["elapsed_s"] for r in rs) / len(rs)
        print(f"  {task_name:24s}: n={len(rs):3d}  avg_steps={avg_steps:6.1f}  avg_elapsed={avg_elapsed:6.1f}s")
    if failed:
        print("\nFailure breakdown (first 10):")
        for f in failed[:10]:
            print(f"  - {f['task']} seed={f['seed']}: {f.get('error', '?')[:120]}")


if __name__ == "__main__":
    main()
