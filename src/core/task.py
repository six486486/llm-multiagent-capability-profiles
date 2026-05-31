from abc import ABC, abstractmethod
from .types import Observation, Action


class Task(ABC):
    name: str

    def __init__(self, n_agents: int, difficulty_config: dict):
        self.n_agents = n_agents
        self.difficulty_config = difficulty_config
        self.agent_ids: list[str] = [f"A{i}" for i in range(n_agents)]

    @abstractmethod
    def reset(self, seed: int) -> dict[str, Observation]: ...

    @abstractmethod
    def step(self, actions: dict[str, Action]) -> tuple[dict[str, Observation], dict, bool]: ...

    @abstractmethod
    def get_outcome(self) -> dict: ...

    def next_actor_ids(self) -> list[str]:
        return self.agent_ids
