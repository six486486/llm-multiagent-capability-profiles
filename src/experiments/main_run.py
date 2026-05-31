"""W2 main run — 35-cell condition matrix × 5 LLMs × 15 replicates ≈ 2625 episodes.

Episode-level checkpointing: each completion appends a JSONL line to
`data/checkpoints/w2_completed.jsonl`. On resume, already-completed
(task, config, llm, seed) tuples are skipped.

Run from D:\\Work\\project_1\\ (conda env llm-agent):
    conda activate llm-agent
    # First verify scope
    python -m src.experiments.main_run --dry-run
    # Real run (background recommended)
    python -m src.experiments.main_run --workers 8
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from src.llms.openrouter import build_lineup
from src.llms.multiplexer import run_batch
from src.tasks.public_goods import PublicGoodsGame, DEFAULT_SYSTEM_PROMPT as PG_PROMPT
from src.tasks.werewolf import Werewolf, DEFAULT_SYSTEM_PROMPT as WW_PROMPT
from src.tasks.hanabi_lite import HanabiLite, DEFAULT_SYSTEM_PROMPT as HL_PROMPT
from src.tasks.sequential_negotiation import SequentialNegotiation, DEFAULT_SYSTEM_PROMPT as SN_PROMPT


# ============================================================================
# Condition matrix — 35 cells total
# ============================================================================

PUBLIC_GOODS_CELLS = [
    {"n_agents": n, "diff": {"n_rounds": r, "endowment": 10, "multiplier": 1.6,
                              "observability": "full", "comm_budget": "free"}}
    for n in [3, 5, 10]
    for r in [5, 15]
]  # 3 × 2 = 6 cells

WEREWOLF_CELLS = [
    {"n_agents": n, "diff": {"role_set": rs, "max_day_rounds": 8,
                              "comm_budget": "bounded", "comm_token_limit": 80}}
    for n in [5, 7, 9]
    for rs in ["simple", "standard", "full"]
]  # 3 × 3 = 9 cells

HANABI_CELLS = [
    {"n_agents": n, "diff": {"colors": ["R", "G", "B"], "history_window": w,
                              "max_turns": 80}}
    for n in [2, 3, 4, 5]
    for w in [-1, 10, 5]
]  # 4 × 3 = 12 cells

NEGOTIATION_CELLS = [
    {"n_agents": n, "diff": {"max_rounds": 10, "approval_rule": rule,
                              "discount_factor": disc, "chat_per_round": 1,
                              "comm_budget": "free"}}
    for n in [3, 5]
    for rule in ["majority", "unanimous"]
    for disc in [0.5, 0.9]
]  # 2 × 2 × 2 = 8 cells

TASK_TABLE = [
    (PublicGoodsGame,         PG_PROMPT, PUBLIC_GOODS_CELLS),
    (Werewolf,                WW_PROMPT, WEREWOLF_CELLS),
    (HanabiLite,              HL_PROMPT, HANABI_CELLS),
    (SequentialNegotiation,   SN_PROMPT, NEGOTIATION_CELLS),
]


def spec_id(task_name: str, n_agents: int, diff: dict, llm_name: str, seed: int) -> str:
    """Deterministic, content-addressed spec ID. Used for checkpoint resume."""
    payload = f"{task_name}|{n_agents}|{json.dumps(diff, sort_keys=True)}|{llm_name}|{seed}"
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def build_main_specs(replicates: int) -> list[dict]:
    clients = build_lineup()
    client_list = list(clients.items())  # deterministic ordering
    specs: list[dict] = []
    for task_idx, (task_cls, prompt, cells) in enumerate(TASK_TABLE):
        for cell_idx, cell in enumerate(cells):
            for llm_idx, (llm_name, client) in enumerate(client_list):
                for r in range(replicates):
                    seed = r * 100_000 + task_idx * 10_000 + cell_idx * 500 + llm_idx
                    task = task_cls(cell["n_agents"], cell["diff"])
                    agent_lineup = {f"A{i}": (client, prompt) for i in range(cell["n_agents"])}
                    sid = spec_id(task.name, cell["n_agents"], cell["diff"], llm_name, seed)
                    specs.append({
                        "task": task,
                        "agent_lineup": agent_lineup,
                        "seed": seed,
                        "max_steps": 300,
                        "_id": sid,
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
    parser.add_argument("--replicates", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/main"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/checkpoints/w2_completed.jsonl"))
    parser.add_argument("--dry-run", action="store_true",
                        help="Show spec count breakdown and exit")
    args = parser.parse_args()

    load_dotenv()
    specs = build_main_specs(replicates=args.replicates)
    total_cells = sum(len(c) for _, _, c in TASK_TABLE)
    print(f"Total specs: {len(specs)} ({total_cells} cells, {args.replicates} reps, 5 LLMs)",
          flush=True)
    cells_by_task = Counter(s["task"].name for s in specs)
    print(f"By task: {dict(cells_by_task)}", flush=True)

    completed = load_completed(args.checkpoint)
    if completed:
        before = len(specs)
        specs = [s for s in specs if s["_id"] not in completed]
        print(f"Resume: {len(completed)} already done; {len(specs)} remaining "
              f"({before - len(specs)} skipped)", flush=True)

    if args.dry_run:
        return

    random.Random(42).shuffle(specs)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    registry = open(args.checkpoint, "a", encoding="utf-8")
    progress_counts: Counter = Counter()

    def progress(i: int, total: int, result: dict) -> None:
        elapsed = result.get("elapsed_s", 0.0)
        task = result.get("task", "?")
        lineup = result.get("lineup") or {}
        llm = next(iter(lineup.values()), "?") if lineup else "?"
        if "error" in result:
            progress_counts[("err", task)] += 1
            print(f"[{i:>4}/{total}] ERR {task:24s} | {llm:24s} | {elapsed:6.1f}s | "
                  f"{result['error'][:60]}", flush=True)
        else:
            progress_counts[("ok", task)] += 1
            steps = result.get("n_steps", 0)
            out = result.get("outcome", {})
            key_metric = (out.get("winner") or out.get("score") or
                          out.get("social_welfare") or out.get("agreement"))
            print(f"[{i:>4}/{total}] OK  {task:24s} | {llm:24s} | "
                  f"steps={steps:>3} | {elapsed:6.1f}s | {key_metric}", flush=True)
        sid = result.get("_spec_id")
        if sid:
            registry.write(json.dumps({"spec_id": sid, "task": task,
                                       "llm": llm, "status": "err" if "error" in result else "ok"}) + "\n")
            registry.flush()

    print(f"Launching {len(specs)} episodes with {args.workers} workers...", flush=True)
    results = run_batch(specs, log_dir=args.log_dir,
                        max_workers=args.workers, on_progress=progress)

    registry.close()

    print("\n=== W2 MAIN RUN SUMMARY ===", flush=True)
    print(f"Total: {len(results)}", flush=True)
    print(f"OK by task: {dict(sorted((t, c) for (s, t), c in progress_counts.items() if s == 'ok'))}",
          flush=True)
    print(f"ERR by task: {dict(sorted((t, c) for (s, t), c in progress_counts.items() if s == 'err'))}",
          flush=True)


if __name__ == "__main__":
    main()
