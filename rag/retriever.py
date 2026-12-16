import argparse
import logging
import os

from .schemas import RetrievedChunk

DEFAULT_TOP_K = 3


def retrieve(question: str, collection, embedder, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    """Кодирует вопрос и возвращает ближайшие чанки в порядке выдачи Weaviate."""
    question = question.strip()
    if not question:
        raise ValueError("Введите непустой вопрос.")
    if top_k < 1:
        raise ValueError("top-k должен быть положительным.")

    from weaviate.classes.query import MetadataQuery

    query_vector, = embedder.embed([question])
    response = collection.query.near_vector(
        near_vector=query_vector,
        limit=top_k,
        return_properties=["document_id", "source_name", "chunk_id", "text"],
        return_metadata=MetadataQuery(distance=True),
    )
    results = []
    for obj in response.objects:
        properties = obj.properties
        distance = obj.metadata.distance
        if distance is None:
            raise RuntimeError("Weaviate не вернул расстояние для найденного чанка.")
        results.append(
            RetrievedChunk(
                document_id=properties["document_id"],
                source_name=properties["source_name"],
                chunk_id=properties["chunk_id"],
                text=properties["text"],
                distance=distance,
            )
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Семантический поиск по базе знаний в Weaviate.")
    parser.add_argument("question", help="Вопрос для поиска")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Сколько чанков вернуть")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Введите непустой вопрос.")
    if args.top_k < 1:
        parser.error("--top-k должен быть положительным.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        import weaviate

        from .embedder import Embedder
        from .weaviate_store import DEFAULT_COLLECTION
    except ModuleNotFoundError:
        logging.error("Установите зависимости командой python3 -m pip install -r rag/requirements.txt.")
        return 1

    if not os.getenv("OPENAI_API_KEY"):
        logging.error("Для получения embedding вопроса задайте OPENAI_API_KEY.")
        return 1

    name = os.getenv("RAG_WEAVIATE_COLLECTION", DEFAULT_COLLECTION)
    try:
        with weaviate.connect_to_local() as client:
            if not client.collections.exists(name):
                logging.error("Коллекция %s отсутствует. Сначала запустите python3 -m rag.index.", name)
                return 1
            with Embedder() as embedder:
                results = retrieve(args.question, client.collections.use(name), embedder, args.top_k)
    except Exception as error:
        logging.error("Поиск не завершён (%s).", type(error).__name__)
        return 1

    if not results:
        print("В коллекции нет найденных чанков.")
    for rank, chunk in enumerate(results, start=1):
        print(
            f"{rank}. distance={chunk.distance:.4f} | source_name={chunk.source_name} | "
            f"chunk_id={chunk.chunk_id}\n{chunk.text}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
