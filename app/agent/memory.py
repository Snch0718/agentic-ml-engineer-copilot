
import json
from pathlib import Path


class ConversationMemory:
    """
    Store recent conversation messages in memory
    and optionally persist them using JSON.
    """

    def __init__(self, max_messages: int = 20):
        if max_messages < 1:
            raise ValueError("max_messages must be at least 1.")

        self.max_messages = max_messages
        self.messages = []

    def add_message(self, role: str, content):
        if not isinstance(role, str) or not role.strip():
            raise ValueError("Message role cannot be empty.")

        if content is None:
            raise ValueError("Message content cannot be None.")

        self.messages.append({
            "role": role,
            "content": content
        })

        self.messages = self.messages[-self.max_messages:]

    def get_messages(self) -> list[dict]:
        return [message.copy() for message in self.messages]

    def clear(self):
        self.messages.clear()

    def get_recent_messages(self, count: int) -> list[dict]:
        if count < 0:
            raise ValueError("Count cannot be negative.")

        return [
            message.copy()
            for message in self.messages[-count:]
        ] if count else []

    def save(self, file_path: str):
        """
        Save conversation memory to a JSON file.
        """

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self.messages,
                file,
                indent=4,
                ensure_ascii=False
            )

    def load(self, file_path: str):
        """
        Load conversation memory from a JSON file.
        """

        path = Path(file_path)

        if not path.exists():
            return

        with path.open("r", encoding="utf-8") as file:
            messages = json.load(file)

        if not isinstance(messages, list):
            raise ValueError("Memory file must contain a list.")

        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not message["role"].strip()
                or "content" not in message
                or message["content"] is None
            ):
                raise ValueError("Memory file contains an invalid message.")

        self.messages = messages[-self.max_messages:]
