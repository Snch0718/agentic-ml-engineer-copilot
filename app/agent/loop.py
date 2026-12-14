
import re

from app.agent.tools import calculate
from app.agent.ml_tools import (
    profile_dataset,
    recommend_model,
    train_baseline_model,
    compare_models
)
from app.rag.rag_tools import search_knowledge_base


class Agent:
    def __init__(self, max_steps: int = 5):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.max_steps = max_steps
        self.history = []

        self.tools = {
            "calculator": calculate,
            "profile_dataset": profile_dataset,
            "recommend_model": recommend_model,
            "train_baseline_model": train_baseline_model,
            "compare_models": compare_models,
            "search_knowledge_base": search_knowledge_base
        }

    def think(self, task: str, observations=None) -> dict:
        """Select a tool using rule-based task routing."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

        # Generate a final response after receiving a tool observation.
        if observations is not None:
            result = observations[-1]

            if isinstance(result, (int, float)):
                return {
                    "type": "final",
                    "response": f"The answer is {result}."
                }

            return {
                "type": "final",
                "response": f"Task completed. Result: {result}"
            }

        # Calculator
        match = re.match(
            r"calculate\s+(.+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "calculator",
                "input": match.group(1)
            }

        # Dataset profiling
        match = re.match(
            r"profile\s+dataset\s+(.+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "profile_dataset",
                "input": match.group(1)
            }

        # Model recommendation
        match = re.match(
            r"recommend\s+models\s+for\s+(.+?)\s+targeting\s+(\S+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "recommend_model",
                "input": {
                    "file_path": match.group(1),
                    "target_column": match.group(2)
                }
            }

        # Baseline model training
        match = re.match(
            r"train\s+(.+?)\s+for\s+(.+?)\s+targeting\s+(\S+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "train_baseline_model",
                "input": {
                    "model_name": match.group(1),
                    "file_path": match.group(2),
                    "target_column": match.group(3)
                }
            }

        # Model comparison
        match = re.match(
            r"compare\s+models\s+for\s+(.+?)\s+targeting\s+(\S+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "compare_models",
                "input": {
                    "file_path": match.group(1),
                    "target_column": match.group(2)
                }
            }

        # RAG knowledge-base search
        match = re.match(
            r"search\s+knowledge\s+base\s+for\s+(.+)",
            task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "search_knowledge_base",
                "input": {
                    "question": match.group(1)
                }
            }

        # Unknown task
        return {
            "type": "final",
            "response": (
                "I don't have a suitable tool for this task yet."
            )
        }

    def run(self, task: str) -> str:
        """Execute the agent's Think -> Act -> Observe loop."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

        self.history = [
            {
                "role": "user",
                "content": task
            }
        ]

        observations = []

        print("\nAGENT STARTED")
        print(f"Task: {task}")

        for step in range(self.max_steps):
            print(f"\nStep {step + 1}")

            action = self.think(
                task,
                observations if observations else None
            )

            print(f"Action: {action}")

            self.history.append({
                "role": "assistant",
                "content": action
            })

            # Return final response.
            if action["type"] == "final":
                self.history.append({
                    "role": "final",
                    "content": action["response"]
                })

                return action["response"]

            # Execute selected tool.
            tool_name = action["tool"]

            if tool_name not in self.tools:
                return f"Unknown tool: {tool_name}"

            tool = self.tools[tool_name]

            try:
                if isinstance(action["input"], dict):
                    result = tool(**action["input"])
                else:
                    result = tool(action["input"])

            except (ValueError, FileNotFoundError) as error:
                result = {"error": str(error)}

            observations.append(result)

            print(f"Observation: {result}")

            # Preserve tool metadata and result in execution history.
            self.history.append({
                "role": "tool",
                "content": {
                    "tool": tool_name,
                    "result": result
                }
            })

        return "Agent stopped: maximum steps reached."
