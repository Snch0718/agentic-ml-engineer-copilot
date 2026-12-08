
import re

from app.agent.tools import calculate
from app.agent.ml_tools import (
    profile_dataset,
    recommend_model,
    train_baseline_model,
    compare_models
)


class Agent:
    def __init__(self, max_steps=5):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.max_steps = max_steps

        # Tool registry
        self.tools = {
            "calculator": calculate,
            "profile_dataset": profile_dataset,
            "recommend_model": recommend_model,
            "train_baseline_model": train_baseline_model,
            "compare_models": compare_models
        }

        # Stores the execution history
        self.history = []

    def think(self, task: str, observations=None) -> dict:
        """
        Decide the next action based on the task
        and previous tool observations.
        """

        if not task or not task.strip():
            raise ValueError("Task cannot be empty.")

        observations = observations or []
        cleaned_task = task.strip()

        # If a tool has already returned a result,
        # produce the final answer.
        if observations:
           last_observation = observations[-1]
           result = last_observation["result"]

           if last_observation["tool"] == "calculator":
              response = f"The answer is {result}."
           else:
              response = f"Task completed. Result: {result}"

           return {
               "type": "final",
               "response": response
          }

        # Calculator routing
        match = re.fullmatch(
            r"calculate\s+(.+)",
            cleaned_task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "calculator",
                "input": match.group(1).strip()
            }

        # Dataset profiling
        match = re.fullmatch(
            r"profile\s+dataset\s+(.+)",
            cleaned_task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "profile_dataset",
                "input": match.group(1).strip()
            }

        # Model recommendation
        match = re.fullmatch(
            r"recommend\s+models\s+for\s+(.+?)\s+targeting\s+(\S+)",
            cleaned_task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "recommend_model",
                "input": {
                    "file_path": match.group(1).strip(),
                    "target_column": match.group(2).strip()
                }
            }

        # Train a baseline model
        match = re.fullmatch(
            r"train\s+(.+?)\s+for\s+(.+?)\s+targeting\s+(\S+)",
            cleaned_task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "train_baseline_model",
                "input": {
                    "model_name": match.group(1).strip(),
                    "file_path": match.group(2).strip(),
                    "target_column": match.group(3).strip()
                }
            }

        # Compare multiple models
        match = re.fullmatch(
            r"compare\s+models\s+for\s+(.+?)\s+targeting\s+(\S+)",
            cleaned_task,
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "compare_models",
                "input": {
                    "file_path": match.group(1).strip(),
                    "target_column": match.group(2).strip()
                }
            }

        return {
            "type": "final",
            "response": (
                "I don't have a suitable tool for this task yet."
            )
        }

    def run(self, task: str) -> str:
        """
        Execute the agent loop.
        """

        if not task or not task.strip():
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

            # 1. Decide what to do
            action = self.think(task, observations)

            self.history.append({
                "role": "assistant",
                "content": action
            })

            print(f"Action: {action}")

            # 2. Check whether the agent is finished
            if action["type"] == "final":
                print("Agent finished.")

                self.history.append({
                    "role": "final",
                    "content": action["response"]
                })

                return action["response"]

            # 3. Execute the requested tool
            if action["type"] == "tool_call":

                tool_name = action["tool"]

                if tool_name not in self.tools:
                    raise ValueError(
                        f"Unknown tool: {tool_name}"
                    )

                tool = self.tools[tool_name]

                try:
                    # Calculator and profiling take one argument.
                    if tool_name in {
                        "calculator",
                        "profile_dataset"
                    }:
                        result = tool(action["input"])

                    # ML tools take named arguments.
                    else:
                        result = tool(**action["input"])

                except (ValueError, FileNotFoundError) as error:
                    return f"Tool execution failed: {error}"

                # 4. Store the observation
                observation = {
                    "tool": tool_name,
                    "input": action["input"],
                    "result": result
                }

                observations.append(observation)

                self.history.append({
                    "role": "tool",
                    "content": observation
                })

                print(f"Observation: {result}")

        return "Agent stopped: maximum steps reached."
