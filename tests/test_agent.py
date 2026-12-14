
import pytest

from app.agent.loop import Agent


def test_agent_selects_calculator():
    agent = Agent()

    action = agent.think("Calculate 12 * 8")

    assert action == {
        "type": "tool_call",
        "tool": "calculator",
        "input": "12 * 8"
    }


def test_agent_handles_case_insensitive_input():
    agent = Agent()

    action = agent.think("CALCULATE 100 / 4")

    assert action["type"] == "tool_call"
    assert action["input"] == "100 / 4"


def test_agent_returns_final_response_for_unknown_task():
    agent = Agent()

    action = agent.think("Explain neural networks")

    assert action["type"] == "final"


def test_agent_rejects_empty_task():
    agent = Agent()

    with pytest.raises(ValueError):
        agent.think("")


def test_agent_rejects_whitespace_task():
    agent = Agent()

    with pytest.raises(ValueError):
        agent.think("   ")


def test_agent_executes_calculator():
    agent = Agent()

    result = agent.run("Calculate 12 * 8")

    assert result == "The answer is 96."


def test_agent_records_execution_history():
    agent = Agent()

    agent.run("Calculate 10 + 5")

    assert len(agent.history) == 5
    assert agent.history[0]["role"] == "user"
    assert agent.history[1]["role"] == "assistant"
    assert agent.history[2]["role"] == "tool"
    assert agent.history[3]["role"] == "assistant"
    assert agent.history[4]["role"] == "final"


def test_agent_handles_unknown_task():
    agent = Agent()

    result = agent.run("Explain neural networks")

    assert "don't have a suitable tool" in result


def test_agent_rejects_empty_task_during_execution():
    agent = Agent()

    with pytest.raises(ValueError):
        agent.run("")


def test_agent_rejects_invalid_max_steps():
    with pytest.raises(ValueError):
        Agent(max_steps=0)


def test_agent_respects_max_steps():
    agent = Agent(max_steps=1)

    result = agent.run("Calculate 12 * 8")

    assert result == "Agent stopped: maximum steps reached."


def test_agent_registers_all_six_tools():
    agent = Agent()

    assert set(agent.tools.keys()) == {
        "calculator",
        "profile_dataset",
        "recommend_model",
        "train_baseline_model",
        "compare_models",
        "search_knowledge_base"
    }


def test_agent_selects_profile_dataset():
    agent = Agent()

    action = agent.think(
        "Profile dataset data/customer_churn_training.csv"
    )

    assert action == {
        "type": "tool_call",
        "tool": "profile_dataset",
        "input": "data/customer_churn_training.csv"
    }


def test_agent_selects_recommend_model():
    agent = Agent()

    action = agent.think(
        "Recommend models for data/customer_churn_training.csv targeting churn"
    )

    assert action == {
        "type": "tool_call",
        "tool": "recommend_model",
        "input": {
            "file_path": "data/customer_churn_training.csv",
            "target_column": "churn"
        }
    }


def test_agent_selects_train_baseline_model():
    agent = Agent()

    action = agent.think(
        "Train logistic_regression for data/customer_churn_training.csv targeting churn"
    )

    assert action == {
        "type": "tool_call",
        "tool": "train_baseline_model",
        "input": {
            "model_name": "logistic_regression",
            "file_path": "data/customer_churn_training.csv",
            "target_column": "churn"
        }
    }


def test_agent_selects_compare_models():
    agent = Agent()

    action = agent.think(
        "Compare models for data/customer_churn_training.csv targeting churn"
    )

    assert action == {
        "type": "tool_call",
        "tool": "compare_models",
        "input": {
            "file_path": "data/customer_churn_training.csv",
            "target_column": "churn"
        }
    }


def test_agent_executes_dataset_profiling():
    agent = Agent()

    result = agent.run(
        "Profile dataset data/customer_churn_training.csv"
    )

    assert "Task completed. Result:" in result

    tool_observation = next(
        entry for entry in agent.history
        if entry["role"] == "tool"
    )

    assert tool_observation["content"]["tool"] == "profile_dataset"
    assert tool_observation["content"]["result"]["rows"] == 300


def test_agent_executes_model_recommendation():
    agent = Agent()

    result = agent.run(
        "Recommend models for data/customer_churn_training.csv targeting churn"
    )

    tool_observation = next(
        entry for entry in agent.history
        if entry["role"] == "tool"
    )

    recommendation = tool_observation["content"]["result"]

    assert "Task completed. Result:" in result
    assert recommendation["problem_type"] == "binary_classification"
    assert "Logistic Regression" in recommendation["recommended_algorithms"]


def test_agent_executes_model_comparison():
    agent = Agent()

    result = agent.run(
        "Compare models for data/customer_churn_training.csv targeting churn"
    )

    tool_observation = next(
        entry for entry in agent.history
        if entry["role"] == "tool"
    )

    comparison = tool_observation["content"]["result"]

    assert "Task completed. Result:" in result
    assert comparison["best_model"] == "logistic_regression"
    assert len(comparison["model_rankings"]) == 3


def test_agent_preserves_history_between_runs():
    agent = Agent()

    agent.run("Calculate 12 * 8")
    agent.run("Calculate 10 + 5")

    user_messages = [
        message
        for message in agent.history
        if message["role"] == "user"
    ]

    assert len(user_messages) == 2
    assert user_messages[0]["content"] == "Calculate 12 * 8"
    assert user_messages[1]["content"] == "Calculate 10 + 5"


def test_agent_saves_and_restores_memory(tmp_path):
    agent = Agent()

    agent.run("Calculate 12 * 8")

    file_path = tmp_path / "agent_memory.json"

    agent.save_memory(str(file_path))

    restored_agent = Agent()
    restored_agent.load_memory(str(file_path))

    assert restored_agent.history == agent.history


def test_agent_clears_memory():
    agent = Agent()

    agent.run("Calculate 12 * 8")
    agent.clear_memory()

    assert agent.history == []


def test_agent_respects_memory_limit():
    agent = Agent(max_memory_messages=3)

    agent.run("Calculate 12 * 8")
    agent.run("Calculate 10 + 5")

    assert len(agent.history) == 3
