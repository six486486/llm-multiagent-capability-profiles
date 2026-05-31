"""Sequential Negotiation — multi-player pie-splitting with alternating offers.

Each round a designated proposer suggests a split (agent_id -> share summing to 1).
Other agents vote accept/reject. If approved per the configured rule, the deal is
final and payoffs = share × current pie. Otherwise the pie shrinks by the
discount factor, the next proposer is chosen, and a new round begins. If no
agreement by max_rounds, all agents get 0.

Optional pre-proposal chat lets agents coordinate.

Difficulty axes consumed from difficulty_config:
  - max_rounds: int (default 10)
  - discount_factor: float in (0, 1] (default 0.9)
  - approval_rule: "unanimous" | "majority" (default) | "proposer"
  - chat_per_round: int speech rounds before each proposal (default 1)
  - comm_budget: "free" | "bounded" | "silent" (default "free")
  - comm_token_limit: int (when comm_budget == "bounded")
"""

import random
from src.core.task import Task
from src.core.types import Observation, Action


DEFAULT_SYSTEM_PROMPT = """You are negotiating with other agents to split a shared pie.

GAME
- Initial pie value 1.0. Each round a rotating proposer suggests a split: non-negative shares per agent summing to 1.0.
- Other agents vote accept/reject. The proposer counts as accept.
- If the approval rule (unanimous / majority / proposer-only) is satisfied, agreement is final and each agent gets share × current_pie.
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


class SequentialNegotiation(Task):
    name = "sequential_negotiation"

    PHASE_CHAT = "chat"
    PHASE_PROPOSAL = "proposal"
    PHASE_VOTE = "vote"
    PHASE_END = "end"

    def __init__(self, n_agents: int, difficulty_config: dict):
        super().__init__(n_agents, difficulty_config)
        self.max_rounds: int = difficulty_config.get("max_rounds", 10)
        self.discount_factor: float = difficulty_config.get("discount_factor", 0.9)
        self.approval_rule: str = difficulty_config.get("approval_rule", "majority")
        self.chat_per_round: int = difficulty_config.get("chat_per_round", 1)
        self.comm_budget: str = difficulty_config.get("comm_budget", "free")
        self.comm_token_limit: int = difficulty_config.get("comm_token_limit", 50)

    def reset(self, seed: int) -> dict[str, Observation]:
        random.seed(seed)
        self.round_idx = 0
        self.proposer_idx = 0
        self.current_pie = 1.0
        self.proposals_history: list[dict] = []
        self.chat_history: list[dict] = []
        self.chat_speakers_this_round: list[str] = []
        self.chat_round_count = 0
        self.current_proposal: dict[str, float] | None = None
        self.current_votes: dict[str, bool] = {}
        self.final_split: dict[str, float] | None = None
        self.phase = self._initial_phase()
        return {aid: self._make_obs(aid) for aid in self.agent_ids}

    def _initial_phase(self) -> str:
        if self.comm_budget == "silent" or self.chat_per_round <= 0:
            return self.PHASE_PROPOSAL
        return self.PHASE_CHAT

    def next_actor_ids(self) -> list[str]:
        if self.phase == self.PHASE_CHAT:
            for aid in self.agent_ids:
                if aid not in self.chat_speakers_this_round:
                    return [aid]
            return []
        if self.phase == self.PHASE_PROPOSAL:
            return [self.agent_ids[self.proposer_idx]]
        if self.phase == self.PHASE_VOTE:
            return [aid for i, aid in enumerate(self.agent_ids) if i != self.proposer_idx]
        return []

    def step(self, actions: dict[str, Action]) -> tuple[dict[str, Observation], dict, bool]:
        if self.phase == self.PHASE_CHAT:
            self._resolve_chat(actions)
        elif self.phase == self.PHASE_PROPOSAL:
            self._resolve_proposal(actions)
        elif self.phase == self.PHASE_VOTE:
            self._resolve_vote(actions)

        if self.round_idx >= self.max_rounds and self.phase != self.PHASE_END:
            self.phase = self.PHASE_END
            if self.final_split is None:
                self.final_split = {aid: 0.0 for aid in self.agent_ids}

        info = {"phase": self.phase, "round": self.round_idx, "pie": self.current_pie}
        done = self.phase == self.PHASE_END
        next_obs = {aid: self._make_obs(aid) for aid in self.agent_ids} if not done else {}
        return next_obs, info, done

    def _resolve_chat(self, actions: dict[str, Action]) -> None:
        speakers = self.next_actor_ids()
        if not speakers:
            return
        speaker = speakers[0]
        if speaker in actions:
            msg = actions[speaker].rationale or ""
            msg = self._apply_comm_budget(msg)
            self.chat_history.append({"round": self.round_idx, "agent": speaker, "msg": msg})
        self.chat_speakers_this_round.append(speaker)
        if len(self.chat_speakers_this_round) >= self.n_agents:
            self.chat_round_count += 1
            self.chat_speakers_this_round = []
            if self.chat_round_count >= self.chat_per_round:
                self.phase = self.PHASE_PROPOSAL
                self.chat_round_count = 0

    def _resolve_proposal(self, actions: dict[str, Action]) -> None:
        proposer = self.agent_ids[self.proposer_idx]
        split = self._coerce_split(actions[proposer].payload) if proposer in actions else None
        if split is None:
            self.proposals_history.append({"round": self.round_idx, "proposer": proposer,
                                           "proposal": None, "invalid": True})
            self._next_round()
            return
        self.current_proposal = split
        self.proposals_history.append({"round": self.round_idx, "proposer": proposer,
                                       "proposal": dict(split)})
        self.phase = self.PHASE_VOTE
        self.current_votes = {}

    def _resolve_vote(self, actions: dict[str, Action]) -> None:
        proposer = self.agent_ids[self.proposer_idx]
        for aid in self.agent_ids:
            if aid == proposer or aid not in actions:
                continue
            self.current_votes[aid] = self._coerce_yes(actions[aid].action_type,
                                                       actions[aid].payload)
        yes_count = sum(1 for v in self.current_votes.values() if v) + 1
        approved = self._check_approval(yes_count)
        last = self.proposals_history[-1]
        last["votes"] = dict(self.current_votes)
        last["approved"] = approved
        if approved:
            self.final_split = dict(self.current_proposal or {})
            self.phase = self.PHASE_END
        else:
            self._next_round()

    def _next_round(self) -> None:
        self.round_idx += 1
        self.current_pie *= self.discount_factor
        self.proposer_idx = (self.proposer_idx + 1) % self.n_agents
        self.current_proposal = None
        self.current_votes = {}
        self.chat_speakers_this_round = []
        self.chat_round_count = 0
        if self.round_idx >= self.max_rounds:
            self.phase = self.PHASE_END
            self.final_split = {aid: 0.0 for aid in self.agent_ids}
        else:
            self.phase = self._initial_phase()

    def _check_approval(self, yes_count: int) -> bool:
        if self.approval_rule == "unanimous":
            return yes_count == self.n_agents
        if self.approval_rule == "majority":
            return yes_count > self.n_agents / 2
        return True

    def get_outcome(self) -> dict:
        if self.final_split is None:
            return {"agreement": False,
                    "payoffs": {aid: 0.0 for aid in self.agent_ids},
                    "rounds_used": self.round_idx,
                    "final_pie": self.current_pie}
        payoffs = {aid: share * self.current_pie for aid, share in self.final_split.items()}
        agreement = any(v > 0 for v in payoffs.values())
        return {"agreement": agreement, "payoffs": payoffs,
                "rounds_used": self.round_idx, "final_pie": self.current_pie}

    def _coerce_split(self, payload) -> dict[str, float] | None:
        if not isinstance(payload, dict):
            return None
        try:
            split = {str(k): float(v) for k, v in payload.items()}
        except (ValueError, TypeError):
            return None
        if set(split.keys()) != set(self.agent_ids):
            return None
        if any(v < 0 for v in split.values()):
            return None
        total = sum(split.values())
        if total <= 0:
            return None
        return {k: v / total for k, v in split.items()}

    @staticmethod
    def _coerce_yes(action_type: str | None, payload) -> bool:
        token = (action_type or "").lower()
        if token in ("accept", "yes", "y", "true"):
            return True
        if token in ("reject", "no", "n", "false"):
            return False
        if isinstance(payload, str):
            return payload.lower() in ("accept", "yes", "y", "true")
        if isinstance(payload, (bool, int)):
            return bool(payload)
        return False

    def _apply_comm_budget(self, msg: str) -> str:
        if self.comm_budget == "free":
            return msg
        if self.comm_budget == "bounded":
            return msg[: self.comm_token_limit * 4]
        return ""

    def _make_obs(self, aid: str) -> Observation:
        return Observation(
            public_state={
                "round": self.round_idx,
                "max_rounds": self.max_rounds,
                "current_pie": self.current_pie,
                "discount_factor": self.discount_factor,
                "approval_rule": self.approval_rule,
                "phase": self.phase,
                "current_proposer": self.agent_ids[self.proposer_idx],
                "n_agents": self.n_agents,
                "agent_ids": list(self.agent_ids),
            },
            private_state={},
            action_history=list(self.proposals_history),
            communication=list(self.chat_history),
            legal_actions=self._legal_actions(aid),
        )

    def _legal_actions(self, aid: str) -> list[str]:
        actors = self.next_actor_ids()
        if aid not in actors:
            return []
        if self.phase == self.PHASE_CHAT:
            return ["speak (put message in `rationale`, payload null)"]
        if self.phase == self.PHASE_PROPOSAL:
            return [f"propose {{<agent_id>: <share>, ...}} over {self.agent_ids} (shares sum to 1)"]
        if self.phase == self.PHASE_VOTE:
            return ["accept", "reject"]
        return []
