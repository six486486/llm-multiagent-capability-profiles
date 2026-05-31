import json
import re
from .types import Observation, Action


class Agent:
    def __init__(self, agent_id: str, llm_client, system_prompt: str):
        self.agent_id = agent_id
        self.llm = llm_client
        self.system_prompt = system_prompt

    def act(self, obs: Observation) -> Action:
        user_prompt = self._format_prompt(obs)
        raw = self.llm.complete(self.system_prompt, user_prompt)
        return self._parse_action(raw, obs)

    def _format_prompt(self, obs: Observation) -> str:
        return (
            f"You are agent {self.agent_id}.\n"
            f"Public state: {obs.public_state}\n"
            f"Your private state: {obs.private_state}\n"
            f"Action history (filtered by observability): {obs.action_history}\n"
            f"Messages (filtered by comm budget): {obs.communication}\n"
            f"Legal actions: {obs.legal_actions}\n"
            f"Respond with a single JSON object: "
            f'{{"action": "...", "payload": ..., "rationale": "..."}}'
        )

    def _parse_action(self, raw: str | None, obs: Observation) -> Action:
        if not raw:
            return Action(self.agent_id, "INVALID", None,
                          rationale=f"empty/null model response; legal={obs.legal_actions}",
                          raw_response=raw)
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
        if not match:
            return Action(self.agent_id, "INVALID", None,
                          rationale=f"no JSON found; legal={obs.legal_actions}",
                          raw_response=raw)
        try:
            parsed = json.loads(match.group())
        except json.JSONDecodeError as e:
            return Action(self.agent_id, "INVALID", None,
                          rationale=f"JSON decode failed: {e}; legal={obs.legal_actions}",
                          raw_response=raw)
        return Action(
            agent_id=self.agent_id,
            action_type=str(parsed.get("action", "INVALID")),
            payload=parsed.get("payload"),
            rationale=parsed.get("rationale"),
            raw_response=raw,
        )
