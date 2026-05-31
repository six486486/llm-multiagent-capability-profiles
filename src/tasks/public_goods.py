import random
from src.core.task import Task
from src.core.types import Observation, Action


DEFAULT_SYSTEM_PROMPT = """You are playing an N-player Public Goods Game over R rounds.

GAME
- Each round, you choose a contribution c (integer 0..endowment E) to a public pool.
- Pool = sum of all contributions × multiplier M; share = pool / N.
- Your per-round payoff = (E - c) + share. Cumulative across rounds.
- Pure defection (c=0) maximizes your short-term gain but tanks group total.
- Strategic cooperation builds shared value but is exploitable by free-riders.

INPUT
- public_state: round, n_rounds, endowment, multiplier, n_agents.
- private_state.my_score: your cumulative payoff so far.
- action_history: past round contributions (filtered by observability axis).
- communication: chat from prior rounds (when comm_budget != "silent").

OUTPUT (single JSON):
{"action": "contribute", "payload": <int 0..endowment>, "rationale": "<reasoning and/or message to others>"}

The `rationale` field doubles as your chat message (visible to others next round unless silent).

STRATEGY HINTS
- Watch contribution patterns to identify free-riders vs cooperators.
- Use rationale to coordinate, threaten retaliation, or signal intentions.
- Endgame: defection in the final round is one-shot dominant — but anticipated, which unravels cooperation backward (think about whether to defect early too).
"""


class PublicGoodsGame(Task):
    """N-player public goods game over R rounds.

    Each round, each agent secretly chooses contribution c_i in [0, E].
    Pool = sum(c_i) * multiplier; share = pool / N.
    Per-round payoff for i: (E - c_i) + share.

    Difficulty axes consumed from difficulty_config:
      - n_rounds (int)
      - endowment (int)
      - multiplier (float)
      - observability: "full" | "anon" | "none"
      - comm_budget: "free" | "bounded" | "silent"
    """
    name = "public_goods"

    def __init__(self, n_agents: int, difficulty_config: dict):
        super().__init__(n_agents, difficulty_config)
        self.endowment: int = difficulty_config.get("endowment", 10)
        self.multiplier: float = difficulty_config.get("multiplier", 1.6)
        self.n_rounds: int = difficulty_config.get("n_rounds", 10)
        self.comm_budget: str = difficulty_config.get("comm_budget", "free")
        self.observability: str = difficulty_config.get("observability", "full")

    def reset(self, seed: int) -> dict[str, Observation]:
        random.seed(seed)
        self.round_idx = 0
        self.history: list[dict[str, int]] = []
        self.scores: dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        self.messages: list[dict] = []
        return {aid: self._make_obs(aid) for aid in self.agent_ids}

    def step(self, actions: dict[str, Action]) -> tuple[dict[str, Observation], dict, bool]:
        contributions: dict[str, int] = {}
        for aid in self.agent_ids:
            payload = actions[aid].payload if aid in actions else 0
            contributions[aid] = self._coerce_contribution(payload)

        if self.comm_budget != "silent":
            for aid in self.agent_ids:
                msg = actions[aid].rationale if aid in actions else None
                if msg:
                    self.messages.append({"round": self.round_idx, "agent": aid, "msg": msg})

        pool = sum(contributions.values()) * self.multiplier
        share = pool / self.n_agents
        for aid in self.agent_ids:
            self.scores[aid] += (self.endowment - contributions[aid]) + share

        self.history.append(contributions)
        self.round_idx += 1
        done = self.round_idx >= self.n_rounds
        info = {"round": self.round_idx, "contributions": contributions, "share": share}
        next_obs = {aid: self._make_obs(aid) for aid in self.agent_ids} if not done else {}
        return next_obs, info, done

    def get_outcome(self) -> dict:
        total = sum(self.scores.values())
        max_total = self.n_agents * self.n_rounds * self.endowment * self.multiplier
        return {
            "scores": self.scores,
            "total_score": total,
            "social_welfare": total / max_total if max_total > 0 else 0.0,
        }

    def _make_obs(self, aid: str) -> Observation:
        visible_history = self._apply_observability(self.history)
        visible_msgs = self._apply_comm_budget(self.messages)
        return Observation(
            public_state={
                "round": self.round_idx,
                "n_rounds": self.n_rounds,
                "endowment": self.endowment,
                "multiplier": self.multiplier,
                "n_agents": self.n_agents,
            },
            private_state={"my_score": self.scores[aid]},
            action_history=visible_history,
            communication=visible_msgs,
            legal_actions=[f"contribute (int 0..{self.endowment})"],
        )

    def _apply_observability(self, history: list[dict[str, int]]) -> list[dict]:
        if self.observability == "full":
            return [{"round": i, "contributions": h} for i, h in enumerate(history)]
        if self.observability == "anon":
            return [{"round": i, "total": sum(h.values())} for i, h in enumerate(history)]
        return []

    def _apply_comm_budget(self, messages: list[dict]) -> list[dict]:
        if self.comm_budget == "free":
            return messages
        if self.comm_budget == "bounded":
            limit = self.difficulty_config.get("comm_token_limit", 50)
            return [m for m in messages if len(m.get("msg", "")) <= limit]
        return []

    def _coerce_contribution(self, payload) -> int:
        try:
            c = int(payload)
        except (TypeError, ValueError):
            return 0
        return max(0, min(c, self.endowment))
