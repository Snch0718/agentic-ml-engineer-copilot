
import re


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> list[str]:
    """
    Split text into overlapping chunks while preserving
    paragraph, sentence, and word boundaries where possible.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    text = text.strip()

    if not text:
        return []

    # Continuous text without whitespace needs character splitting.
    if not any(char.isspace() for char in text):
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])

            if end >= len(text):
                break

            start = end - chunk_overlap

        return chunks

    # Split into paragraphs.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            if len(sentence) <= chunk_size:
                units.append(sentence)
                continue

            # Split oversized sentences at word boundaries.
            current = ""

            for word in sentence.split():

                # Handle a word longer than the chunk limit.
                if len(word) > chunk_size:
                    if current:
                        units.append(current)
                        current = ""

                    for start in range(0, len(word), chunk_size):
                        units.append(word[start:start + chunk_size])

                    continue

                candidate = f"{current} {word}".strip()

                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        units.append(current)

                    current = word

            if current:
                units.append(current)

    # Combine units while enforcing the maximum chunk size.
    chunks = []
    current_chunk = ""

    for unit in units:

        candidate = f"{current_chunk} {unit}".strip()

        if len(candidate) <= chunk_size:
            current_chunk = candidate
            continue

        if current_chunk:
            chunks.append(current_chunk)

        # Build overlap from complete words in the previous chunk.
        overlap_words = []

        for word in reversed(current_chunk.split()):
            proposed = " ".join([word] + overlap_words)

            if len(proposed) > chunk_overlap:
                break

            overlap_words.insert(0, word)

        overlap = " ".join(overlap_words)

        # Reduce overlap until the new chunk fits.
        while overlap and len(f"{overlap} {unit}") > chunk_size:
            overlap_words.pop(0)
            overlap = " ".join(overlap_words)

        current_chunk = f"{overlap} {unit}".strip()

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
