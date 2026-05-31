"""Parallel batch runner across the LLM lineup.

Uses ThreadPoolExecutor to run many episodes concurrently. Per-LLM rate
limit handling is delegated to LLMClient retry/backoff. For W2 main run
(~3200 episodes), we run 5-10 episodes in parallel; OpenRouter handles
upstream throttling, our retry logic absorbs transient 429s.
"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
from src.core.runner import EpisodeRunner
from src.core.agent import Agent
from src.core.task import Task


def run_batch(
    specs: list[dict],
    log_dir: Path,
    max_workers: int = 5,
    on_progress: Callable[[int, int, dict], None] | None = None,
) -> list[dict]:
    """Run a batch of episodes in parallel.

    Each spec dict must contain:
      - "task": Task instance (one per episode; do not share across episodes)
      - "agent_lineup": dict[agent_id -> (LLMClient, system_prompt_str)]
      - "seed": int
      - "max_steps": int (optional, default 200)
    """
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_one, spec, log_dir): spec for spec in specs}
        completed = 0
        for fut in as_completed(futures):
            completed += 1
            spec = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {
                    "task": spec["task"].name,
                    "config": dict(spec["task"].difficulty_config),
                    "lineup": {aid: c.name for aid, (c, _) in spec["agent_lineup"].items()},
                    "seed": spec["seed"],
                    "error": f"{type(e).__name__}: {e}",
                }
            if "_id" in spec:
                result["_spec_id"] = spec["_id"]
            results.append(result)
            if on_progress:
                on_progress(completed, len(specs), result)
    return results


def _run_one(spec: dict, log_dir: Path) -> dict:
    task: Task = spec["task"]
    agents = {
        aid: Agent(aid, client, system_prompt)
        for aid, (client, system_prompt) in spec["agent_lineup"].items()
    }
    runner = EpisodeRunner(task, agents, log_dir, max_steps=spec.get("max_steps", 200))
    llm_name = next(iter(spec["agent_lineup"].values()))[0].name
    print(f"  [start] {task.name:24s} | {llm_name:24s} | seed={spec['seed']}", flush=True)
    start = time.time()
    log = runner.run(spec["seed"])
    elapsed = time.time() - start
    return {
        "task": task.name,
        "config": dict(task.difficulty_config),
        "lineup": {aid: c.name for aid, (c, _) in spec["agent_lineup"].items()},
        "seed": spec["seed"],
        "outcome": log.outcome,
        "elapsed_s": elapsed,
        "n_steps": len(log.transcript),
    }
