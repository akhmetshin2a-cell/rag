import logging
import unicodedata
from pathlib import Path

from .schemas import Document

logger = logging.getLogger(__name__)
DEFAULT_KNOWLEDGE_BASE = Path(__file__).resolve().parent / "knowledge_base"


def clean_text(text: str) -> str:
    """Нормализует Unicode и пробелы, сохраняя границы непустых строк."""
    lines = unicodedata.normalize("NFC", text).splitlines()
    normalized_lines = (" ".join(line.split()) for line in lines)
    return "\n".join(line for line in normalized_lines if line)


def load_documents(directory: Path = DEFAULT_KNOWLEDGE_BASE) -> list[Document]:
    """Возвращает непустые TXT-документы в порядке имён файлов."""
    documents = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() != ".txt" or not path.is_file():
            continue
        try:
            text = clean_text(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError) as error:
            logger.warning("Не удалось прочитать %s: %s", path, error)
            continue
        if not text:
            logger.warning("Пропущен пустой документ %s", path)
            continue
        documents.append(Document(source=path.name, text=text))
    return documents
