
from app.llm.client import ask_model


def main():
    prompt = """
    Explain what an AI agent is.

    Explain it from the perspective of a
    machine learning engineer.
    """

    print("Sending request to LLM...\n")

    answer = ask_model(prompt)

    print("AI RESPONSE:")
    print(answer)


if __name__ == "__main__":
    main()
