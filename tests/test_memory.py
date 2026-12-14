
import pytest

from app.agent.memory import ConversationMemory


def test_memory_stores_messages():
    memory = ConversationMemory()

    memory.add_message("user", "Hello")
    memory.add_message("assistant", "Hi!")

    messages = memory.get_messages()

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["content"] == "Hi!"


def test_memory_respects_max_messages():
    memory = ConversationMemory(max_messages=2)

    memory.add_message("user", "Message 1")
    memory.add_message("assistant", "Message 2")
    memory.add_message("user", "Message 3")

    messages = memory.get_messages()

    assert len(messages) == 2
    assert messages[0]["content"] == "Message 2"
    assert messages[1]["content"] == "Message 3"


def test_memory_returns_copy():
    memory = ConversationMemory()

    memory.add_message("user", "Original")

    messages = memory.get_messages()
    messages[0]["content"] = "Modified"

    assert memory.get_messages()[0]["content"] == "Original"


def test_memory_clears_messages():
    memory = ConversationMemory()

    memory.add_message("user", "Hello")
    memory.clear()

    assert memory.get_messages() == []


def test_memory_rejects_invalid_max_messages():
    with pytest.raises(ValueError):
        ConversationMemory(max_messages=0)


def test_memory_rejects_empty_role():
    memory = ConversationMemory()

    with pytest.raises(ValueError):
        memory.add_message("", "Hello")


def test_memory_rejects_none_content():
    memory = ConversationMemory()

    with pytest.raises(ValueError):
        memory.add_message("user", None)


def test_memory_returns_recent_messages():
    memory = ConversationMemory()

    for number in range(1, 5):
        memory.add_message("user", f"Message {number}")

    recent = memory.get_recent_messages(2)

    assert len(recent) == 2
    assert recent[0]["content"] == "Message 3"
    assert recent[1]["content"] == "Message 4"


def test_memory_saves_to_json(tmp_path):
    memory = ConversationMemory()

    memory.add_message("user", "Hello")
    memory.add_message("assistant", "Hi!")

    file_path = tmp_path / "memory.json"

    memory.save(str(file_path))

    assert file_path.exists()


def test_memory_loads_from_json(tmp_path):
    file_path = tmp_path / "memory.json"

    original = ConversationMemory()
    original.add_message("user", "Hello")
    original.add_message("assistant", "Hi!")
    original.save(str(file_path))

    restored = ConversationMemory()
    restored.load(str(file_path))

    assert restored.get_messages() == original.get_messages()


def test_memory_loads_only_recent_messages(tmp_path):
    file_path = tmp_path / "memory.json"

    original = ConversationMemory(max_messages=5)

    for number in range(5):
        original.add_message("user", f"Message {number}")

    original.save(str(file_path))

    restored = ConversationMemory(max_messages=2)
    restored.load(str(file_path))

    assert len(restored.get_messages()) == 2
    assert restored.get_messages()[0]["content"] == "Message 3"


def test_memory_handles_missing_file(tmp_path):
    memory = ConversationMemory()

    memory.load(str(tmp_path / "missing.json"))

    assert memory.get_messages() == []


def test_memory_rejects_invalid_json_structure(tmp_path):
    file_path = tmp_path / "memory.json"
    file_path.write_text('{"invalid": "structure"}', encoding="utf-8")

    memory = ConversationMemory()

    with pytest.raises(ValueError):
        memory.load(str(file_path))


def test_memory_rejects_invalid_message(tmp_path):
    file_path = tmp_path / "memory.json"
    file_path.write_text(
        '[{"role": "", "content": "Hello"}]',
        encoding="utf-8"
    )

    memory = ConversationMemory()

    with pytest.raises(ValueError):
        memory.load(str(file_path))
