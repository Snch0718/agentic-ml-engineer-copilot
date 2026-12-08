# Agentic ML Engineer Copilot

An AI agent engineering learning project focused on building an intelligent assistant for machine learning engineering workflows.

The project is being developed incrementally, starting with foundational LLM integration and progressing toward autonomous tool usage, RAG, memory, evaluation, and deployment.

## Project Goals

- Understand LLM application architecture.
- Build an agent loop from scratch using Python.
- Develop tools for dataset analysis and ML workflows.
- Implement Retrieval-Augmented Generation (RAG).
- Explore agent memory, planning, and reasoning.
- Add evaluation, testing, and safety mechanisms.
- Deploy the application using FastAPI and Docker.

## Technology Stack

- Python
- OpenAI API (optional; future integration)
- Pandas and NumPy
- Scikit-learn
- FastAPI
- Pytest
- Docker
- GitHub Actions

## Current Progress

### Step 1: LLM Client Foundation

- Created a configurable LLM client interface.
- Implemented a local mock LLM provider.
- Added optional OpenAI API integration.
- Configured environment-based provider selection.
- Added unit tests using Pytest.
- Verified application execution without API credits.

**Tests:** 3 passed.

## Project Structure

```text
app/
  llm/
    client.py
  main.py
tests/
  test_client.py
docs/
notebooks/
```

## Setup

Clone the repository:

```bash
git clone https://github.com/Snch0718/agentic-ml-engineer-copilot.git
cd agentic-ml-engineer-copilot
```

Create a virtual environment:

```bash
py -3.14 -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure `.env`:

```env
LLM_PROVIDER=mock
OPENAI_MODEL=gpt-5.4-mini
```

Run the application:

```bash
python -m app.main
```

Run tests:

```bash
python -m pytest -v
```

## Development Philosophy

This project prioritizes understanding the underlying engineering concepts before adopting agent frameworks.

The initial implementation uses a mock LLM provider so development and testing can proceed without paid API access.

## License

MIT