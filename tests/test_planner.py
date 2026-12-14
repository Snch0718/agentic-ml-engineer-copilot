import pytest

from app.agent.planner import TaskPlanner


def test_planner_creates_ml_workflow():
    planner = TaskPlanner()

    plan = planner.create_plan(
        "Analyze the dataset, recommend models, train them, and compare performance"
    )

    assert plan == [
        "profile_dataset",
        "recommend_model",
        "train_baseline_model",
        "compare_models"
    ]


def test_planner_identifies_calculator():
    planner = TaskPlanner()

    assert planner.create_plan("Calculate 12 * 8") == ["calculator"]


def test_planner_identifies_rag():
    planner = TaskPlanner()

    assert planner.create_plan(
        "Search knowledge base for Random Forest"
    ) == ["search_knowledge_base"]


def test_planner_handles_unknown_task():
    planner = TaskPlanner()

    assert planner.create_plan("Tell me a joke") == ["unknown_task"]


def test_planner_rejects_empty_task():
    planner = TaskPlanner()

    with pytest.raises(ValueError):
        planner.create_plan("")