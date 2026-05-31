from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    public_state: dict
    private_state: dict
    action_history: list[dict] = field(default_factory=list)
    communication: list[dict] = field(default_factory=list)
    legal_actions: list[str] = field(default_factory=list)
    role: str | None = None


@dataclass
class Action:
    agent_id: str
    action_type: str
    payload: Any
    rationale: str | None = None
    raw_response: str | None = None


@dataclass
class EpisodeLog:
    task_name: str
    config: dict
    agent_lineup: dict[str, str]
    transcript: list[dict] = field(default_factory=list)
    final_state: dict | None = None
    outcome: dict | None = None
