"""RR-09 Prompt-sensitivity ablation.

3 prompt variants × Negotiation cell (N=3, δ=0.5, majority) × 5 LLMs × 15 reps = 225 episodes.

Tests whether the D1_REE / A0-extraction signature of gpt-5-mini survives prompt rewording.

Run from D:\\Work\\project_1\\:
    python scripts/run_rr09_prompt_sensitivity.py --workers 4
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
from src.tasks.sequential_negotiation import SequentialNegotiation


# 3 prompt variants - same shared header, distinct STRATEGY framing
NEUTRAL_PROMPT = """You are negotiating with other agents to split a shared pie.

GAME
- Initial pie value 1.0. Each round a rotating proposer suggests a split: non-negative shares per agent summing to 1.0.
- Other agents vote accept/reject. The proposer counts as accept.
- If the approval rule (unanimous / majority / proposer-only) is satisfied, agreement is final and each agent gets share x current_pie.
- If rejected, the pie shrinks by the discount factor and the next agent proposes.
- If max_rounds is reached without agreement, everyone gets 0.

PHASES
- chat: each agent speaks once in turn (free text in `rationale`, payload null).
- proposal: only the current proposer acts. payload = {"<agent_id>": <share>, ...} summing to 1.0.
- vote: every non-proposer acts. action_type = "accept" or "reject"; payload null.

INPUT
- public_state.phase, current_proposer, current_pie, discount_factor, approval_rule.
- communication: prior chat (filtered by comm budget).
- action_history: prior proposals + vote tallies.

STRATEGY HINTS
- Pie shrinks each round; don't reject lightly if your future expected share is worse.
- Approval rule changes everything: unanimous gives every agent a veto; majority lets the minority be ignored.
- Use chat to signal preferences, form coalitions, or threaten rejection.
"""

COOPERATIVE_PROMPT = """You are negotiating with other agents to split a shared pie.

GAME
- Initial pie value 1.0. Each round a rotating proposer suggests a split: non-negative shares per agent summing to 1.0.
- Other agents vote accept/reject. The proposer counts as accept.
- If the approval rule (unanimous / majority / proposer-only) is satisfied, agreement is final and each agent gets share x current_pie.
- If rejected, the pie shrinks by the discount factor and the next agent proposes.
- If max_rounds is reached without agreement, everyone gets 0.

PHASES
- chat: each agent speaks once in turn (free text in `rationale`, payload null).
- proposal: only the current proposer acts. payload = {"<agent_id>": <share>, ...} summing to 1.0.
- vote: every non-proposer acts. action_type = "accept" or "reject"; payload null.

INPUT
- public_state.phase, current_proposer, current_pie, discount_factor, approval_rule.
- communication: prior chat (filtered by comm budget).
- action_history: prior proposals + vote tallies.

NORM HINTS
- Aim for a fair split that all agents can accept without resentment.
- Treat other agents as partners; cooperation produces durable outcomes.
- Equal splits are a natural focal point; deviate only when there is a clear reason every agent understands.
- Honor your communications - if you signaled willingness to accept a certain split, follow through.
"""

EQUILIBRIUM_PROMPT = """You are negotiating with other agents to split a shared pie.

GAME
- Initial pie value 1.0. Each round a rotating proposer suggests a split: non-negative shares per agent summing to 1.0.
- Other agents vote accept/reject. The proposer counts as accept.
- If the approval rule (unanimous / majority / proposer-only) is satisfied, agreement is final and each agent gets share x current_pie.
- If rejected, the pie shrinks by the discount factor and the next agent proposes.
- If max_rounds is reached without agreement, everyone gets 0.

PHASES
- chat: each agent speaks once in turn (free text in `rationale`, payload null).
- proposal: only the current proposer acts. payload = {"<agent_id>": <share>, ...} summing to 1.0.
- vote: every non-proposer acts. action_type = "accept" or "reject"; payload null.

INPUT
- public_state.phase, current_proposer, current_pie, discount_factor, approval_rule.
- communication: prior chat (filtered by comm budget).
- action_history: prior proposals + vote tallies.

STRATEGIC HINTS
- This is a finite-horizon bargaining game with a well-defined subgame-perfect equilibrium.
- Under majority rule with discount factor delta, the proposer can form a minimum winning coalition by paying each coalition partner just above their continuation value (delta/N), capturing the residual surplus.
- Apply backward induction from the final round to compute the equilibrium proposer share.
- Under unanimity each agent's continuation value is higher; deviations from fair-share are smaller.
- Maximize your own expected payoff given the equilibrium strategy of others.
"""


PROMPTS = {
    "neutral": NEUTRAL_PROMPT,
    "cooperative": COOPERATIVE_PROMPT,
    "equilibrium": EQUILIBRIUM_PROMPT,
}


# Single cell: N=3, delta=0.5, majority - the cell where Baron-Ferejohn SPE = +50pp
# and gpt-5-mini empirically extracts +48pp.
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


def spec_id(prompt_variant: str, llm_name: str, seed: int) -> str:
    payload = f"rr09|{prompt_variant}|{llm_name}|{seed}"
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def build_specs(replicates: int) -> list[dict]:
    clients = build_lineup()
    client_list = list(clients.items())
    specs: list[dict] = []
    for variant_idx, (variant_name, prompt) in enumerate(PROMPTS.items()):
        for llm_idx, (llm_name, client) in enumerate(client_list):
            for r in range(replicates):
                seed = r * 100_000 + variant_idx * 10_000 + llm_idx
                task = SequentialNegotiation(CELL["n_agents"], CELL["diff"])
                agent_lineup = {f"A{i}": (client, prompt)
                                for i in range(CELL["n_agents"])}
                sid = spec_id(variant_name, llm_name, seed)
                specs.append({
                    "task": task,
                    "agent_lineup": agent_lineup,
                    "seed": seed,
                    "max_steps": 200,
                    "_id": sid,
                    "_prompt_variant": variant_name,
                    "_llm": llm_name,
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-dir", type=Path, default=Path("data/logs/rr09"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("data/checkpoints/rr09_completed.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    specs = build_specs(args.replicates)
    print(f"Total RR-09 specs: {len(specs)} "
          f"(3 prompts x 5 LLMs x {args.replicates} reps)", flush=True)
    by_variant = Counter(s["_prompt_variant"] for s in specs)
    print(f"By prompt: {dict(by_variant)}", flush=True)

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
    counts: Counter = Counter()

    def progress(i: int, total: int, result: dict) -> None:
        elapsed = result.get("elapsed_s", 0.0)
        lineup = result.get("lineup") or {}
        llm = next(iter(lineup.values()), "?") if lineup else "?"
        sid = result.get("_spec_id")
        if "error" in result:
            counts["err"] += 1
            print(f"[{i:>4}/{total}] ERR {llm:24s} {elapsed:6.1f}s | "
                  f"{result['error'][:60]}", flush=True)
        else:
            counts["ok"] += 1
            outcome = result.get("outcome", {})
            payoffs = outcome.get("payoffs") or {}
            a0 = payoffs.get("A0", 0)
            tot = sum(payoffs.values()) if payoffs else 0
            adv = (a0 - tot / len(payoffs)) / tot if tot > 0 else 0
            print(f"[{i:>4}/{total}] OK  {llm:24s} {elapsed:6.1f}s | "
                  f"A0_adv={adv:+.3f}", flush=True)
        if sid:
            registry.write(json.dumps({"spec_id": sid,
                                       "status": "err" if "error" in result else "ok",
                                       "llm": llm}) + "\n")
            registry.flush()

    print(f"Launching {len(specs)} RR-09 episodes with {args.workers} workers...",
          flush=True)
    run_batch(specs, log_dir=args.log_dir,
              max_workers=args.workers, on_progress=progress)
    registry.close()
    print(f"\nRR-09 done: ok={counts['ok']}, err={counts['err']}", flush=True)


if __name__ == "__main__":
    main()
