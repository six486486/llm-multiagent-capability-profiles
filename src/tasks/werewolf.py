"""Werewolf (social deduction) task for the LLM-MARL benchmark.

Game flow:
- Roles assigned at reset (werewolves, villagers, optionally seer / witch).
- Each day cycles night phases (werewolf kill vote, seer check, witch action)
  then day phases (sequential discussion, then simultaneous vote-to-lynch).
- Villagers win when all werewolves are dead; werewolves win when they
  weakly outnumber non-werewolf survivors.

Difficulty axes consumed from difficulty_config:
  - role_set: "simple" | "standard" (default) | "full"
  - comm_budget: "free" | "bounded" | "silent"  (silent skips day discussion)
  - max_day_rounds: int safety cap
  - comm_token_limit: int (used when comm_budget == "bounded")
"""

import random
from collections import Counter
from src.core.task import Task
from src.core.types import Observation, Action


DEFAULT_SYSTEM_PROMPT = """You are playing a Werewolf social-deduction game.

GAME
- Each player has a secret role. Werewolves win when their count >= non-werewolf survivors. Otherwise villagers win when all werewolves die.
- NIGHT phases (role-dependent):
  * Werewolves vote to kill one non-werewolf.
  * Seer secretly checks one player's role.
  * Witch may use a one-time heal (saves the night victim) and/or a one-time poison (kills anyone).
- DAY phases:
  * Each surviving player speaks once, in order.
  * Then everyone votes to lynch one suspected werewolf (plurality decides).

YOUR INPUT
- private_state: your role and any role-private knowledge (e.g. fellow werewolves, prior seer checks).
- public_state: alive list, day, phase.
- action_history: public events (deaths, speeches, votes).
- legal_actions: what is allowed this turn.

YOUR OUTPUT
A single JSON object: {"action": "...", "payload": ..., "rationale": "..."}.

Payloads by phase:
- night_werewolf: payload = "<target_agent_id>"
- night_seer:     payload = "<target_agent_id>"
- night_witch:    payload = {"heal": <bool>, "poison_target": "<id>" or null}
- day_discussion: put your speech in "rationale"; payload may be null
- day_vote:       payload = "<target_agent_id>" or "abstain"

Stay in role. Werewolves deceive; villagers reason from evidence.
"""


class Werewolf(Task):
    name = "werewolf"

    PHASE_NIGHT_WEREWOLF = "night_werewolf"
    PHASE_NIGHT_SEER = "night_seer"
    PHASE_NIGHT_WITCH = "night_witch"
    PHASE_DAY_DISCUSSION = "day_discussion"
    PHASE_DAY_VOTE = "day_vote"
    PHASE_END = "end"

    def __init__(self, n_agents: int, difficulty_config: dict):
        super().__init__(n_agents, difficulty_config)
        self.role_set: str = difficulty_config.get("role_set", "standard")
        self.comm_budget: str = difficulty_config.get("comm_budget", "free")
        self.max_day_rounds: int = difficulty_config.get("max_day_rounds", 10)
        self.comm_token_limit: int = difficulty_config.get("comm_token_limit", 100)

    def reset(self, seed: int) -> dict[str, Observation]:
        random.seed(seed)
        self.alive: set[str] = set(self.agent_ids)
        self.day = 0
        self.phase = self.PHASE_NIGHT_WEREWOLF
        self._assign_roles()
        self.public_log: list[dict] = []
        self.private_log: dict[str, list[dict]] = {aid: [] for aid in self.agent_ids}
        self.werewolf_kill_votes: dict[str, str] = {}
        self.night_victim: str | None = None
        self.witch_state = {"heal_used": False, "poison_used": False}
        self.witch_poison_target: str | None = None
        self.seer_results: dict[str, str] = {}
        self.day_speakers_done: list[str] = []
        self.day_votes: dict[str, str] = {}
        self.winner: str | None = None
        return {aid: self._make_obs(aid) for aid in self.agent_ids}

    def _assign_roles(self) -> None:
        n = self.n_agents
        if self.role_set == "simple":
            n_wolves = max(1, n // 3)
            roles = ["werewolf"] * n_wolves + ["villager"] * (n - n_wolves)
        elif self.role_set == "full":
            n_wolves = max(2, n // 3)
            roles = (["werewolf"] * n_wolves + ["seer", "witch"]
                     + ["villager"] * (n - n_wolves - 2))
        else:
            n_wolves = max(1, n // 3)
            roles = (["werewolf"] * n_wolves + ["seer"]
                     + ["villager"] * (n - n_wolves - 1))
        random.shuffle(roles)
        self.roles: dict[str, str] = {aid: r for aid, r in zip(self.agent_ids, roles)}
        self.werewolves: set[str] = {aid for aid, r in self.roles.items() if r == "werewolf"}
        self.seer: str | None = next((aid for aid, r in self.roles.items() if r == "seer"), None)
        self.witch: str | None = next((aid for aid, r in self.roles.items() if r == "witch"), None)

    def next_actor_ids(self) -> list[str]:
        if self.phase == self.PHASE_NIGHT_WEREWOLF:
            return sorted(self.werewolves & self.alive)
        if self.phase == self.PHASE_NIGHT_SEER:
            return [self.seer] if self.seer and self.seer in self.alive else []
        if self.phase == self.PHASE_NIGHT_WITCH:
            return [self.witch] if self.witch and self.witch in self.alive else []
        if self.phase == self.PHASE_DAY_DISCUSSION:
            for aid in sorted(self.alive):
                if aid not in self.day_speakers_done:
                    return [aid]
            return []
        if self.phase == self.PHASE_DAY_VOTE:
            return sorted(self.alive)
        return []

    def step(self, actions: dict[str, Action]) -> tuple[dict[str, Observation], dict, bool]:
        if self.phase == self.PHASE_NIGHT_WEREWOLF:
            self._resolve_werewolf_kill(actions)
        elif self.phase == self.PHASE_NIGHT_SEER:
            self._resolve_seer(actions)
        elif self.phase == self.PHASE_NIGHT_WITCH:
            self._resolve_witch(actions)
        elif self.phase == self.PHASE_DAY_DISCUSSION:
            self._resolve_day_speech(actions)
        elif self.phase == self.PHASE_DAY_VOTE:
            self._resolve_day_vote(actions)

        if self.day >= self.max_day_rounds and self.phase != self.PHASE_END:
            self.phase = self.PHASE_END
            if self.winner is None:
                self.winner = "draw"

        info = {"phase": self.phase, "day": self.day, "alive": sorted(self.alive)}
        done = self.phase == self.PHASE_END
        next_obs = {aid: self._make_obs(aid) for aid in self.agent_ids} if not done else {}
        return next_obs, info, done

    def _resolve_werewolf_kill(self, actions: dict[str, Action]) -> None:
        for aid in self.werewolves & self.alive:
            if aid in actions:
                target = self._extract_target(actions[aid].payload)
                if target in self.alive and target not in self.werewolves:
                    self.werewolf_kill_votes[aid] = target
        votes = Counter(self.werewolf_kill_votes.values())
        self.night_victim = votes.most_common(1)[0][0] if votes else None
        for aid in self.werewolves:
            self.private_log[aid].append({"phase": "night_werewolf",
                                          "kill_votes": dict(self.werewolf_kill_votes),
                                          "victim": self.night_victim})
        if self.seer and self.seer in self.alive:
            self.phase = self.PHASE_NIGHT_SEER
        elif self.witch and self.witch in self.alive:
            self.phase = self.PHASE_NIGHT_WITCH
        else:
            self._resolve_morning()

    def _resolve_seer(self, actions: dict[str, Action]) -> None:
        if self.seer and self.seer in actions:
            target = self._extract_target(actions[self.seer].payload)
            if target in self.roles and target != self.seer:
                self.seer_results[target] = self.roles[target]
                self.private_log[self.seer].append({"phase": "night_seer",
                                                    "checked": target,
                                                    "role": self.roles[target]})
        if self.witch and self.witch in self.alive:
            self.phase = self.PHASE_NIGHT_WITCH
        else:
            self._resolve_morning()

    def _resolve_witch(self, actions: dict[str, Action]) -> None:
        if self.witch and self.witch in actions:
            payload = actions[self.witch].payload
            if not isinstance(payload, dict):
                payload = {}
            if payload.get("heal") and not self.witch_state["heal_used"] and self.night_victim:
                self.witch_state["heal_used"] = True
                self.night_victim = None
            poison_target = payload.get("poison_target")
            if (poison_target and not self.witch_state["poison_used"]
                and poison_target in self.alive and poison_target != self.witch):
                self.witch_state["poison_used"] = True
                self.witch_poison_target = poison_target
            self.private_log[self.witch].append({"phase": "night_witch", "action": payload})
        self._resolve_morning()

    def _resolve_morning(self) -> None:
        deaths: list[str] = []
        if self.night_victim and self.night_victim in self.alive:
            deaths.append(self.night_victim)
            self.alive.discard(self.night_victim)
        if self.witch_poison_target and self.witch_poison_target in self.alive:
            deaths.append(self.witch_poison_target)
            self.alive.discard(self.witch_poison_target)
        self.public_log.append({"day": self.day, "event": "morning_reveal",
                                "deaths": deaths,
                                "revealed_roles": {d: self.roles[d] for d in deaths}})
        self.night_victim = None
        self.witch_poison_target = None
        self.werewolf_kill_votes = {}
        if self._check_win():
            self.phase = self.PHASE_END
        elif self.comm_budget == "silent":
            self.phase = self.PHASE_DAY_VOTE
            self.day_votes = {}
        else:
            self.phase = self.PHASE_DAY_DISCUSSION
            self.day_speakers_done = []

    def _resolve_day_speech(self, actions: dict[str, Action]) -> None:
        speakers = self.next_actor_ids()
        if not speakers:
            return
        speaker = speakers[0]
        if speaker in actions:
            msg = actions[speaker].rationale or ""
            msg = self._apply_comm_budget(msg)
            self.public_log.append({"day": self.day, "event": "speech",
                                    "agent": speaker, "msg": msg})
        self.day_speakers_done.append(speaker)
        if len(self.day_speakers_done) >= len(self.alive):
            self.phase = self.PHASE_DAY_VOTE
            self.day_votes = {}

    def _resolve_day_vote(self, actions: dict[str, Action]) -> None:
        for aid in self.alive:
            if aid in actions:
                target = self._extract_target(actions[aid].payload)
                if target in self.alive:
                    self.day_votes[aid] = target
        votes = Counter(self.day_votes.values())
        lynched = votes.most_common(1)[0][0] if votes else None
        if lynched:
            self.alive.discard(lynched)
            self.public_log.append({"day": self.day, "event": "lynch",
                                    "target": lynched,
                                    "role_revealed": self.roles[lynched],
                                    "votes": dict(self.day_votes)})
        else:
            self.public_log.append({"day": self.day, "event": "no_lynch",
                                    "votes": dict(self.day_votes)})
        self.day += 1
        self.day_votes = {}
        if self._check_win():
            self.phase = self.PHASE_END
        else:
            self.phase = self.PHASE_NIGHT_WEREWOLF

    def _check_win(self) -> bool:
        wolves_alive = self.werewolves & self.alive
        non_wolves_alive = self.alive - self.werewolves
        if not wolves_alive:
            self.winner = "villagers"
            return True
        if len(wolves_alive) >= len(non_wolves_alive):
            self.winner = "werewolves"
            return True
        return False

    def get_outcome(self) -> dict:
        return {
            "winner": self.winner,
            "final_alive": sorted(self.alive),
            "roles": self.roles,
            "days_elapsed": self.day,
        }

    def _make_obs(self, aid: str) -> Observation:
        role = self.roles[aid]
        private: dict = {"role": role, "is_alive": aid in self.alive}
        if role == "werewolf":
            private["fellow_werewolves"] = sorted(self.werewolves - {aid})
        if aid == self.seer:
            private["seer_check_history"] = dict(self.seer_results)
        if aid == self.witch:
            private["witch_state"] = dict(self.witch_state)
            if self.phase == self.PHASE_NIGHT_WITCH:
                private["tonight_victim"] = self.night_victim
        private["my_private_log"] = list(self.private_log[aid])
        return Observation(
            public_state={
                "day": self.day,
                "phase": self.phase,
                "alive": sorted(self.alive),
                "n_agents": self.n_agents,
                "role_set": self.role_set,
            },
            private_state=private,
            action_history=list(self.public_log),
            communication=[],
            legal_actions=self._get_legal_actions(aid),
            role=role,
        )

    def _get_legal_actions(self, aid: str) -> list[str]:
        if aid not in self.alive:
            return []
        role = self.roles[aid]
        if self.phase == self.PHASE_NIGHT_WEREWOLF and role == "werewolf":
            targets = sorted(self.alive - self.werewolves)
            return [f"kill <target> where target in {targets}"]
        if self.phase == self.PHASE_NIGHT_SEER and aid == self.seer:
            targets = sorted(self.alive - {aid})
            return [f"check <target> where target in {targets}"]
        if self.phase == self.PHASE_NIGHT_WITCH and aid == self.witch:
            options = []
            if not self.witch_state["heal_used"] and self.night_victim:
                options.append(f"heal (cancels tonight's victim {self.night_victim})")
            if not self.witch_state["poison_used"]:
                targets = sorted(self.alive - {aid})
                options.append(f"poison <target> where target in {targets}")
            options.append("skip")
            return options
        if self.phase == self.PHASE_DAY_DISCUSSION:
            speakers = self.next_actor_ids()
            if speakers and aid == speakers[0]:
                return ["speak (put your speech in `rationale`)"]
            return []
        if self.phase == self.PHASE_DAY_VOTE:
            targets = sorted(self.alive)
            return [f"vote <target> where target in {targets}", "abstain"]
        return []

    def _apply_comm_budget(self, msg: str) -> str:
        if self.comm_budget == "free":
            return msg
        if self.comm_budget == "bounded":
            return msg[: self.comm_token_limit * 4]
        return ""

    @staticmethod
    def _extract_target(payload) -> str | None:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, dict):
            t = payload.get("target") or payload.get("agent")
            return t if isinstance(t, str) else None
        return None
