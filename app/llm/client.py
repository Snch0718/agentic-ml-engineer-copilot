
import os

from dotenv import load_dotenv

load_dotenv()


def mock_llm_response(prompt: str) -> str:
    """
    Simulate an LLM response without making an API call.
    This is for development and testing only.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    return f"""
[MOCK LLM RESPONSE — No API call was made]

I received your prompt:

{prompt.strip()}

This is a simulated response. A real language model
would analyze your prompt and generate an answer.
"""


def ask_model(prompt: str) -> str:
    """
    Send a prompt to the configured LLM provider.
    Defaults to the local mock provider.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    provider = os.getenv("LLM_PROVIDER", "mock").lower()

    if provider == "mock":
        return mock_llm_response(prompt)

    elif provider == "openai":
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing.")

        client = OpenAI(api_key=api_key)

        model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")

        response = client.responses.create(
            model=model,
            input=prompt
        )

        return response.output_text

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
