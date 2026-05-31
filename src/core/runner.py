import json
import time
import uuid
from pathlib import Path
from .types import EpisodeLog
from .task import Task
from .agent import Agent


class EpisodeRunner:
    def __init__(self, task: Task, agents: dict[str, Agent],
                 log_dir: Path, max_steps: int = 200):
        self.task = task
        self.agents = agents
        self.log_dir = Path(log_dir)
        self.max_steps = max_steps

    def run(self, seed: int) -> EpisodeLog:
        obs_dict = self.task.reset(seed)
        log = EpisodeLog(
            task_name=self.task.name,
            config={"seed": seed, **self.task.difficulty_config},
            agent_lineup={aid: a.llm.name for aid, a in self.agents.items()},
        )
        done = False
        info: dict = {}
        step = 0
        while not done and step < self.max_steps:
            actors = self.task.next_actor_ids()
            actions: dict = {}
            for aid in actors:
                action = self.agents[aid].act(obs_dict[aid])
                actions[aid] = action
                log.transcript.append({
                    "step": step,
                    "agent": aid,
                    "obs": self._obs_to_dict(obs_dict[aid]),
                    "action": action.__dict__,
                    "ts": time.time(),
                })
            obs_dict, info, done = self.task.step(actions)
            step += 1

        log.final_state = info
        log.outcome = self.task.get_outcome()
        self._save(log)
        return log

    def _save(self, log: EpisodeLog) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{log.task_name}_{uuid.uuid4().hex[:12]}.json"
        with open(self.log_dir / fname, "w", encoding="utf-8") as f:
            json.dump({
                "task_name": log.task_name,
                "config": log.config,
                "agent_lineup": log.agent_lineup,
                "transcript": log.transcript,
                "final_state": log.final_state,
                "outcome": log.outcome,
            }, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _obs_to_dict(obs) -> dict:
        return {
            "public_state": obs.public_state,
            "private_state": obs.private_state,
            "action_history": obs.action_history,
            "communication": obs.communication,
            "legal_actions": obs.legal_actions,
            "role": obs.role,
        }
