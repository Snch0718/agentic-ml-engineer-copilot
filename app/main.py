
from app.agent.loop import Agent


def main():
    agent = Agent(max_steps=5)

    task = "Calculate 12 * 8"

    response = agent.run(task)

    print("\nFINAL ANSWER:")
    print(response)

    print("\nEXECUTION HISTORY:")

    for entry in agent.history:
        print(entry)


if __name__ == "__main__":
    main()
