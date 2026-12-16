import argparse
import logging
import os

from .chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunk_document
from .loader import load_documents


def main() -> int:
    parser = argparse.ArgumentParser(description="Индексация локальной базы знаний.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Размер чанка в словах")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="Перекрытие в словах")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.chunk_size:
        parser.error("Требуется 0 <= overlap < chunk-size.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        import weaviate

        from .embedder import Embedder
        from .weaviate_store import DEFAULT_COLLECTION, get_or_create_collection, store_chunks
    except ModuleNotFoundError:
        logging.error("Установите зависимости командой python3 -m pip install -r rag/requirements.txt.")
        return 1

    if not os.getenv("OPENAI_API_KEY"):
        logging.error("Для получения embeddings задайте переменную OPENAI_API_KEY.")
        return 1

    try:
        documents = load_documents()
        chunks = [
            chunk
            for document in documents
            for chunk in chunk_document(document, args.chunk_size, args.overlap)
        ]
        if not chunks:
            logging.error("В базе знаний нет чанков для индексации.")
            return 1

        name = os.getenv("RAG_WEAVIATE_COLLECTION", DEFAULT_COLLECTION)
        with weaviate.connect_to_local() as client:
            collection = get_or_create_collection(client, name)
            with Embedder() as embedder:
                logging.info("Получаю embeddings для %d чанков через %s.", len(chunks), embedder.model)
                vectors = embedder.embed([chunk.text for chunk in chunks])
            verified = store_chunks(collection, chunks, vectors)
            total = collection.aggregate.over_all(total_count=True).total_count
        logging.info("Проверено записей: %d. Всего объектов в %s: %d.", verified, name, total)
    except Exception as error:
        logging.error("Индексация не завершена (%s).", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
