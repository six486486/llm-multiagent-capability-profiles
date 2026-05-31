"""Hanabi-Lite — cooperative card game with partial observability.

Each player sees others' hands but not their own. Cooperatively play
cards in rank order (1→max_rank) per color. Hints cost tokens, discards
refill tokens, max_strikes misplays end the game.

Difficulty axes consumed from difficulty_config:
  - colors: list of color symbols (default ["R","G","B"])
  - hand_size: cards per player (defaults to 5 for ≤3 players, 4 otherwise)
  - history_window: prior actions visible to each obs (-1 = unlimited)
  - max_hint_tokens: default 8
  - max_strikes: default 3
  - max_turns: safety cap on episode length
"""

import random
from src.core.task import Task
from src.core.types import Observation, Action


DEFAULT_SYSTEM_PROMPT = """You are playing Hanabi-Lite, a cooperative card game.

GAME
- Deck: configurable colors × ranks 1-5. Each color has three 1s, two each of 2/3/4, one 5.
- Goal: cooperatively play each color's cards in order 1→2→3→4→5. Max score = ranks × colors.
- You SEE other players' hands but NOT your own.
- max_strikes misplays end the game.
- Hints cost 1 hint token (cap max_hint_tokens). Discards refill 1 hint token.

ON YOUR TURN choose ONE:
  - play <index>: play card at this hand index. Wrong-rank play = strike.
  - discard <index>: discard, gain 1 hint token (only when below max).
  - hint: tell another player about a color OR a rank in their hand. Must match ≥1 of their cards.

INPUT
- private_state.visible_hands: other players' hands as [color, rank].
- private_state.own_hand_size: how many cards you hold.
- public_state: played stacks, discards, hint_tokens, strikes, deck_remaining.
- action_history: prior plays/discards/hints (possibly windowed).

OUTPUT (single JSON):
- {"action": "play", "payload": <index_int>, "rationale": "..."}
- {"action": "discard", "payload": <index_int>, "rationale": "..."}
- {"action": "hint", "payload": {"target": "<agent_id>", "feature": "<color_letter or rank_int>"}, "rationale": "..."}

Hints are scarce. Track what each player has been told. Plays are blind from your view — use hints + visible cards + theory of mind about teammates.
"""


class HanabiLite(Task):
    name = "hanabi_lite"

    def __init__(self, n_agents: int, difficulty_config: dict):
        super().__init__(n_agents, difficulty_config)
        self.colors: list[str] = difficulty_config.get("colors", ["R", "G", "B"])
        default_hand = 5 if n_agents <= 3 else 4
        self.hand_size: int = difficulty_config.get("hand_size", default_hand)
        self.max_hint_tokens: int = difficulty_config.get("max_hint_tokens", 8)
        self.max_strikes: int = difficulty_config.get("max_strikes", 3)
        self.history_window: int = difficulty_config.get("history_window", -1)
        self.max_turns: int = difficulty_config.get("max_turns", 80)
        self.ranks_dist: list[int] = [1, 1, 1, 2, 2, 3, 3, 4, 4, 5]
        self.max_rank: int = max(self.ranks_dist)

    def reset(self, seed: int) -> dict[str, Observation]:
        random.seed(seed)
        self.deck: list[tuple[str, int]] = []
        for c in self.colors:
            for r in self.ranks_dist:
                self.deck.append((c, r))
        random.shuffle(self.deck)
        self.hands: dict[str, list[tuple[str, int]]] = {aid: [] for aid in self.agent_ids}
        for aid in self.agent_ids:
            for _ in range(self.hand_size):
                if self.deck:
                    self.hands[aid].append(self.deck.pop())
        self.played: dict[str, int] = {c: 0 for c in self.colors}
        self.discards: list[tuple[str, int]] = []
        self.hint_tokens = self.max_hint_tokens
        self.strikes = 0
        self.current_player_idx = 0
        self.turn_count = 0
        self.history: list[dict] = []
        self.last_round_started = False
        self.turns_after_deck = 0
        self.done = False
        self.win = False
        return {aid: self._make_obs(aid) for aid in self.agent_ids}

    def next_actor_ids(self) -> list[str]:
        if self.done:
            return []
        return [self.agent_ids[self.current_player_idx]]

    def step(self, actions: dict[str, Action]) -> tuple[dict[str, Observation], dict, bool]:
        current_aid = self.agent_ids[self.current_player_idx]
        if current_aid in actions:
            self._apply_action(current_aid, actions[current_aid])
        else:
            self.history.append({"turn": self.turn_count, "player": current_aid,
                                 "action_type": "skip", "reason": "no action submitted"})
        self.turn_count += 1

        max_score = self.max_rank * len(self.colors)
        if self.strikes >= self.max_strikes:
            self.done = True
        elif sum(self.played.values()) == max_score:
            self.done = True
            self.win = True
        elif self.turn_count >= self.max_turns:
            self.done = True
        else:
            if not self.deck and not self.last_round_started:
                self.last_round_started = True
                self.turns_after_deck = 0
            elif self.last_round_started:
                self.turns_after_deck += 1
                if self.turns_after_deck >= self.n_agents:
                    self.done = True
            if not self.done:
                self.current_player_idx = (self.current_player_idx + 1) % self.n_agents

        info = self._info()
        next_obs = {aid: self._make_obs(aid) for aid in self.agent_ids} if not self.done else {}
        return next_obs, info, self.done

    def _apply_action(self, aid: str, action: Action) -> None:
        atype = action.action_type
        payload = action.payload

        if atype == "play":
            idx = self._coerce_int(payload)
            if idx is None or idx < 0 or idx >= len(self.hands[aid]):
                self._record_invalid(aid, "play_invalid_index", payload)
                return
            card = self.hands[aid].pop(idx)
            color, rank = card
            if self.played[color] + 1 == rank:
                self.played[color] = rank
                if rank == self.max_rank:
                    self.hint_tokens = min(self.hint_tokens + 1, self.max_hint_tokens)
                self.history.append({"turn": self.turn_count, "player": aid,
                                     "action_type": "play", "card": list(card), "result": "success"})
            else:
                self.strikes += 1
                self.discards.append(card)
                self.history.append({"turn": self.turn_count, "player": aid,
                                     "action_type": "play", "card": list(card), "result": "misplay"})
            if self.deck:
                self.hands[aid].append(self.deck.pop())

        elif atype == "discard":
            if self.hint_tokens >= self.max_hint_tokens:
                self._record_invalid(aid, "discard_when_max_hints", payload)
                return
            idx = self._coerce_int(payload)
            if idx is None or idx < 0 or idx >= len(self.hands[aid]):
                self._record_invalid(aid, "discard_invalid_index", payload)
                return
            card = self.hands[aid].pop(idx)
            self.discards.append(card)
            self.hint_tokens = min(self.hint_tokens + 1, self.max_hint_tokens)
            self.history.append({"turn": self.turn_count, "player": aid,
                                 "action_type": "discard", "card": list(card)})
            if self.deck:
                self.hands[aid].append(self.deck.pop())

        elif atype == "hint":
            if self.hint_tokens <= 0:
                self._record_invalid(aid, "no_hint_tokens", payload)
                return
            if not isinstance(payload, dict):
                self._record_invalid(aid, "hint_bad_payload", payload)
                return
            target = payload.get("target")
            feature = payload.get("feature")
            if target not in self.hands or target == aid:
                self._record_invalid(aid, "hint_invalid_target", payload)
                return
            matches = self._matching_indices(self.hands[target], feature)
            if not matches:
                self._record_invalid(aid, "hint_no_match", payload)
                return
            self.hint_tokens -= 1
            self.history.append({"turn": self.turn_count, "player": aid,
                                 "action_type": "hint", "target": target,
                                 "feature": feature, "matched_indices": matches})
        else:
            self._record_invalid(aid, "unknown_action", atype)

    def _record_invalid(self, aid: str, reason: str, payload) -> None:
        self.history.append({"turn": self.turn_count, "player": aid,
                             "action_type": "invalid", "reason": reason,
                             "payload": str(payload)})

    @staticmethod
    def _matching_indices(hand: list, feature) -> list[int]:
        try:
            r = int(feature)
            return [i for i, c in enumerate(hand) if c[1] == r]
        except (ValueError, TypeError):
            return [i for i, c in enumerate(hand) if c[0] == feature]

    @staticmethod
    def _coerce_int(x) -> int | None:
        try:
            return int(x)
        except (ValueError, TypeError):
            return None

    def _make_obs(self, aid: str) -> Observation:
        visible_hands = {a: [list(c) for c in h] for a, h in self.hands.items() if a != aid}
        history = (self.history if self.history_window < 0
                   else self.history[-self.history_window:])
        return Observation(
            public_state={
                "current_player": self.agent_ids[self.current_player_idx],
                "played": dict(self.played),
                "discards": [list(c) for c in self.discards],
                "hint_tokens": self.hint_tokens,
                "max_hint_tokens": self.max_hint_tokens,
                "strikes": self.strikes,
                "max_strikes": self.max_strikes,
                "deck_remaining": len(self.deck),
                "colors": self.colors,
                "max_rank": self.max_rank,
                "n_agents": self.n_agents,
            },
            private_state={
                "visible_hands": visible_hands,
                "own_hand_size": len(self.hands[aid]),
            },
            action_history=history,
            communication=[],
            legal_actions=self._legal_actions(aid),
        )

    def _legal_actions(self, aid: str) -> list[str]:
        if aid != self.agent_ids[self.current_player_idx] or self.done:
            return []
        opts = [f"play <index 0..{len(self.hands[aid]) - 1}>"]
        if self.hint_tokens < self.max_hint_tokens:
            opts.append(f"discard <index 0..{len(self.hands[aid]) - 1}>")
        if self.hint_tokens > 0:
            opts.append('hint {"target": "<agent_id>", "feature": "<color_letter or rank_int>"}')
        return opts

    def _info(self) -> dict:
        return {
            "turn_count": self.turn_count,
            "score": sum(self.played.values()),
            "strikes": self.strikes,
            "done": self.done,
        }

    def get_outcome(self) -> dict:
        return {
            "win": self.win,
            "score": sum(self.played.values()),
            "max_score": self.max_rank * len(self.colors),
            "strikes": self.strikes,
            "turn_count": self.turn_count,
            "deck_remaining": len(self.deck),
            "played": dict(self.played),
        }
