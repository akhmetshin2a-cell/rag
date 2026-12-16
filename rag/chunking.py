import re

from .schemas import Chunk, Document

DEFAULT_CHUNK_SIZE = 45
DEFAULT_OVERLAP = 10


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Разбивает документ на окна по словам, сохраняя исходные переносы."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Требуется 0 <= overlap < chunk_size.")

    words = list(re.finditer(r"\S+", document.text))
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        text = document.text[words[start].start():words[end - 1].end()]
        chunks.append(
            Chunk(
                document_id=document.source,
                source_name=document.source,
                chunk_id=f"{document.source}:{len(chunks) + 1}",
                text=text,
            )
        )
        if end == len(words):
            break
    return chunks
