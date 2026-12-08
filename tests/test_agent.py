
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
