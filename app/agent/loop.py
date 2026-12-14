
import re

from app.agent.memory import ConversationMemory
from app.agent.planner import TaskPlanner
from app.agent.tools import calculate
from app.agent.ml_tools import (
    profile_dataset,
    recommend_model,
    train_baseline_model,
    compare_models
)
from app.rag.rag_tools import search_knowledge_base


class Agent:
    def __init__(
        self,
        max_steps: int = 5,
        max_memory_messages: int = 100
    ):
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")

        self.max_steps = max_steps

        self.memory = ConversationMemory(
            max_messages=max_memory_messages
        )

        self.planner = TaskPlanner()

        self.tools = {
            "calculator": calculate,
            "profile_dataset": profile_dataset,
            "recommend_model": recommend_model,
            "train_baseline_model": train_baseline_model,
            "compare_models": compare_models,
            "search_knowledge_base": search_knowledge_base
        }

    @property
    def history(self):
        """Maintain compatibility with the existing history interface."""
        return self.memory.get_messages()

    def save_memory(self, file_path: str):
        """Save agent conversation memory to disk."""
        self.memory.save(file_path)

    def load_memory(self, file_path: str):
        """Restore agent conversation memory from disk."""
        self.memory.load(file_path)

    def clear_memory(self):
        """Clear the agent's conversation memory."""
        self.memory.clear()

    def extract_workflow_context(self, task: str) -> dict:
        """
        Extract dataset path, target column, and model name
        from a multi-step ML workflow request.
        """

        match = re.search(
            r"([\w./\\-]+\.csv)\s+targeting\s+(\w+)",
            task,
            re.IGNORECASE
        )

        if not match:
            raise ValueError(
                "Multi-step ML workflows must specify a CSV path "
                "and target column using: "
                "'data/file.csv targeting column_name'."
            )

        model_match = re.search(
            r"train\s+([\w-]+)",
            task,
            re.IGNORECASE
        )

        return {
            "file_path": match.group(1),
            "target_column": match.group(2),
            "model_name": (
                model_match.group(1)
                if model_match
                else "logistic_regression"
            )
        }

    def think(self, task: str, observations=None) -> dict:
        """Select a tool using rule-based task routing."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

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

        return {
            "type": "final",
            "response": (
                "I don't have a suitable tool for this task yet."
            )
        }
    
    def execute_plan(self, task: str) -> dict:
        """
        Execute a multi-step ML workflow using the task planner.
        """

        plan = self.planner.create_plan(task)

        workflow_tools = {
            "profile_dataset",
            "recommend_model",
            "train_baseline_model",
            "compare_models"
        }

        if not plan or not set(plan).issubset(workflow_tools):
            raise ValueError(
                "This executor only supports multi-step ML workflows."
            )

        context = self.extract_workflow_context(task)

        file_path = context["file_path"]
        target_column = context["target_column"]
        model_name = context["model_name"]

        results = {}

        for step in plan:
            print(f"\nExecuting: {step}")

            if step == "profile_dataset":
                result = self.tools[step](
                    file_path=file_path
                )

            elif step == "recommend_model":
                result = self.tools[step](
                    file_path=file_path,
                    target_column=target_column
                )

            elif step == "train_baseline_model":
                result = self.tools[step](
                    file_path=file_path,
                    target_column=target_column,
                    model_name=model_name
                )

            elif step == "compare_models":
                result = self.tools[step](
                    file_path=file_path,
                    target_column=target_column
                )

            results[step] = result

            print(f"Completed: {step}")

        return {
            "plan": plan,
            "results": results
        }

    
    def run(self, task: str) -> str:
        """Execute a task using planning or the Think -> Act -> Observe loop."""

        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

        self.memory.add_message("user", task)

        print("\nAGENT STARTED")
        print(f"Task: {task}")

        # Detect multi-step ML workflows.
        plan = self.planner.create_plan(task)

        workflow_tools = {
            "profile_dataset",
            "recommend_model",
            "train_baseline_model",
            "compare_models"
        }

        is_ml_workflow = (
            len(plan) > 1
            and set(plan).issubset(workflow_tools)
        )

        if is_ml_workflow:
            try:
                workflow_result = self.execute_plan(task)

                self.memory.add_message(
                    "assistant",
                    {
                        "type": "workflow",
                        "plan": workflow_result["plan"]
                    }
                )

                self.memory.add_message(
                    "tool",
                    {
                        "tool": "execute_plan",
                        "result": workflow_result
                    }
                )

                response = (
                    "Workflow completed successfully. "
                    f"Executed steps: {', '.join(workflow_result['plan'])}. "
                    f"Best model: "
                    f"{workflow_result['results'].get('compare_models', {}).get('best_model', 'Not evaluated')}."
                )

                self.memory.add_message("final", response)

                return response

            except (ValueError, FileNotFoundError) as error:
                response = f"Workflow failed: {error}"
                self.memory.add_message("final", response)
                return response

        # Existing single-tool Think -> Act -> Observe loop.
        observations = []

        for step in range(self.max_steps):
            print(f"\nStep {step + 1}")

            action = self.think(
                task,
                observations if observations else None
            )

            print(f"Action: {action}")

            self.memory.add_message("assistant", action)

            if action["type"] == "final":
                self.memory.add_message(
                    "final",
                    action["response"]
                )
                return action["response"]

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

            self.memory.add_message(
                "tool",
                {
                    "tool": tool_name,
                    "result": result
                }
            )

        return "Agent stopped: maximum steps reached."

