"""An agent role: a prompt, a set of tools, and what the role hands on.  Partitioner and gridder are roles."""

from __future__ import annotations


from polycube_agent.agents.base import Outcome, ToolAgent
from polycube_agent.prompts.render import render



class Role(ToolAgent):
    """Runs one stage: assemble the task from the config, run the loop, record the answer."""

    def perform(self, stage_cfg: dict, resume: bool = False) -> Outcome:
        task, how = render(stage_cfg["prompt"], stage_cfg.get("slots", {}), self.ws)
        if stage_cfg.get("preface"):                 # written by the program, not by the task template
            task = stage_cfg["preface"].rstrip() + "\n\n" + task
            how = {**how, "preface": True}
        self.ws.put(f"{self.role}/task.md", "program", "prompts.render", data=task, **how)
        outcome = self.run(task, stage_cfg.get("attach", []), resume=resume)
        self.ws.put(f"{self.role}/answer.md", "model", self.role, data=outcome.answer or "",
                    status=outcome.status, steps=outcome.steps, tool_counts=outcome.tool_counts)
        return outcome
