from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """Очищенный текст и имя файла для ссылки на источник."""

    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Фрагмент документа с идентификатором и ссылкой на источник."""

    document_id: str
    source_name: str
    chunk_id: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk(Chunk):
    """Фрагмент и косинусное расстояние от вектора запроса."""

    distance: float
