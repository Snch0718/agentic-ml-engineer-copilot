
import re


class TaskPlanner:
    """
    Break complex tasks into smaller executable steps.
    """

    def create_plan(self, task: str) -> list[str]:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Task cannot be empty.")

        plan = []

        # Match complete words, not substrings inside filenames.
        if re.search(r"\b(profile|analyze)\b", task, re.IGNORECASE):
            plan.append("profile_dataset")

        if re.search(r"\brecommend\b", task, re.IGNORECASE):
            plan.append("recommend_model")

        if re.search(r"\btrain\b", task, re.IGNORECASE):
            plan.append("train_baseline_model")

        if re.search(r"\bcompare\b", task, re.IGNORECASE):
            plan.append("compare_models")

        if re.search(r"\b(search|knowledge)\b", task, re.IGNORECASE):
            plan.append("search_knowledge_base")

        if re.search(r"\bcalculate\b", task, re.IGNORECASE):
            plan.append("calculator")

        if not plan:
            plan.append("unknown_task")

        return plan
