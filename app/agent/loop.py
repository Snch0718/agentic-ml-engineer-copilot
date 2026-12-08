
import re

from app.agent.tools import calculate


class Agent:
    def __init__(self, max_steps=5):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.max_steps = max_steps

        # Tool registry
        self.tools = {
            "calculator": calculate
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

        # If a tool has already returned a result,
        # produce the final answer.
        if observations:
            result = observations[-1]["result"]

            return {
                "type": "final",
                "response": f"The answer is {result}."
            }

        match = re.fullmatch(
            r"calculate\s+(.+)",
            task.strip(),
            re.IGNORECASE
        )

        if match:
            return {
                "type": "tool_call",
                "tool": "calculator",
                "input": match.group(1).strip()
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
                    result = tool(action["input"])

                except ValueError as error:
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
