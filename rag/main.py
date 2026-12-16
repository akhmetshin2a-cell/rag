import logging

from .chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_document
from .loader import load_documents


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        documents = load_documents()
    except OSError as error:
        logging.error("Не удалось открыть базу знаний: %s", error)
        return 1

    if not documents:
        logging.error("В базе знаний нет читаемых непустых TXT-документов.")
        return 1

    print(f"Загружено документов: {len(documents)}")
    chunks = []
    for document in documents:
        document_chunks = chunk_document(document)
        chunks.extend(document_chunks)
        print(
            f"{document.source} — {len(document.text)} симв., "
            f"чанков: {len(document_chunks)}"
        )

    print(
        f"\nВсего чанков: {len(chunks)}. Размер окна: {DEFAULT_CHUNK_SIZE} слов, "
        f"перекрытие: {DEFAULT_OVERLAP} слов."
    )
    for chunk in chunks[:3]:
        print(
            f"\ndocument_id={chunk.document_id} | source_name={chunk.source_name} | "
            f"chunk_id={chunk.chunk_id}\n{chunk.text}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
