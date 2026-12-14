
from pathlib import Path

from pypdf import PdfReader


def load_document(file_path: str) -> dict:
    """
    Load a PDF, TXT, or Markdown document.

    Returns the extracted text and original filename.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if not path.is_file():
        raise ValueError("The provided path must be a file.")

    extension = path.suffix.lower()

    if extension not in {".txt", ".md", ".pdf"}:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if extension in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")

    else:
        reader = PdfReader(str(path))

        pages = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages.append(page_text)

        text = "\n".join(pages)

    text = text.strip()

    if not text:
        raise ValueError("Document contains no extractable text.")

    return {
        "source": path.name,
        "text": text
    }
