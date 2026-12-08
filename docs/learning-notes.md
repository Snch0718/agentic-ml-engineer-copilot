
## Step 2: Understanding the Agent Execution Loop

### 1. What is an agent?

An agent is a system that receives a task, decides what action to take, executes that action, observes the result, and determines whether further action is needed.

An agent can use tools to interact with external systems rather than relying exclusively on text generation.

### 2. Tool calling

A tool is a Python function that an agent can invoke to perform a specific operation.

In this project, the calculator is our first tool.

The agent does not directly perform the calculation. It selects the calculator, passes the expression, and receives the result.

### 3. Tool registry

The tool registry maps tool names to Python functions.

Example:

```python
self.tools = {
    "calculator": calculate
}
```

This makes it possible to register additional tools without putting their implementation directly inside the agent's decision logic.

### 4. The agent execution loop

The execution loop follows these stages:

1. Receive the task.
2. Decide on an action.
3. Execute the selected tool.
4. Store the tool result as an observation.
5. Decide whether to continue or finish.
6. Return the final response.

### 5. Observations

An observation is information returned by a tool.

For example:

```python
{
    "tool": "calculator",
    "input": "12 * 8",
    "result": 96
}
```

The agent uses this observation to construct its final answer.

### 6. Execution history

The agent maintains a history containing:

- User task
- Assistant tool-call decision
- Tool execution result
- Assistant final decision
- Final response

This is execution tracking, not yet persistent conversational memory.

### 7. Maximum execution steps

The `max_steps` parameter limits how many iterations the agent can perform.

This prevents an agent from running indefinitely if it cannot complete a task.

### 8. Current limitations

- Decisions are based on regular expressions, not LLM reasoning.
- Only one calculator tool is registered.
- The current implementation handles one tool call per task.
- Memory is not persistent.
- Tool selection is not yet dynamic.

### Interview explanation

I implemented a basic agent execution framework from scratch in Python. It uses a tool registry to map tool names to callable functions and an execution loop to select actions, execute tools, capture observations, and generate final responses. I also implemented execution history tracking, configurable step limits, and unit tests using pytest.

The initial implementation uses rule-based decision-making so that I can understand the underlying agent architecture before introducing LLM-driven tool calling and more advanced agent frameworks.
