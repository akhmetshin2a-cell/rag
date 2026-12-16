import argparse
import os
from dataclasses import dataclass

from .relevance import DEFAULT_MAX_DISTANCE, select_context
from .retriever import DEFAULT_TOP_K, retrieve
from .schemas import RetrievedChunk


@dataclass(frozen=True)
class Case:
    question: str
    source: str = ""
    evidence: str = ""

    def matches(self, chunk: RetrievedChunk) -> bool:
        return bool(self.evidence and chunk.source_name == self.source and self.evidence in chunk.text)


CASES = (
    Case("Во сколько коворкинг открывается в выходные?", "01_access.txt", "в выходные — с 10:00"),
    Case("За какое время можно бесплатно отменить бронь стола?", "02_desks.txt", "за два часа до начала"),
    Case("Сколько человек помещается в переговорной «Юг»?", "03_meeting_rooms.txt", "«Юг» рассчитан на восемь"),
    Case("Как называется гостевая сеть Wi-Fi?", "04_wifi.txt", "Mayak Guest"),
    Case("Сколько страниц печати входит в дневное бронирование?", "05_printing.txt", "входят десять страниц"),
    Case("Сколько стоит месячный абонемент в «Маяк»?"),
    Case("Можно ли прийти в коворкинг с собакой?"),
    Case("Как поменять резину на велосипеде?"),
)


def evaluate(collection, embedder, top_k: int, max_distance: float) -> None:
    raw_hits = filtered_hits = empty_negatives = passed_without_evidence = 0
    raw_unmatched = filtered_unmatched = raw_total = filtered_total = 0
    positive_count = sum(bool(case.evidence) for case in CASES)
    for case in CASES:
        chunks = retrieve(case.question, collection, embedder, top_k)
        selected = select_context(chunks, max_distance)
        raw_matches = sum(case.matches(chunk) for chunk in chunks)
        selected_matches = sum(case.matches(chunk) for chunk in selected)
        raw_total += len(chunks)
        filtered_total += len(selected)
        raw_unmatched += len(chunks) - raw_matches
        filtered_unmatched += len(selected) - selected_matches
        raw_hits += bool(raw_matches)
        filtered_hits += bool(selected_matches)
        empty_negatives += not case.evidence and not selected
        passed_without_evidence += not case.evidence and bool(selected)

        print(f"\n{case.question}")
        print(f"Эталон: {case.source} — {case.evidence}" if case.evidence else "Факта в базе нет.")
        if not chunks:
            print("  Выдача пуста.")
        for rank, chunk in enumerate(chunks, start=1):
            decision = "прошёл" if chunk in selected else "отфильтрован"
            label = "есть эталонный факт" if case.matches(chunk) else "нет эталонного факта"
            print(f"  {rank}. {chunk.chunk_id} | {chunk.distance:.4f} | {decision} | {label}")
            print(f"     {' '.join(chunk.text.split())}")

    print(f"\nЭталон в top-{top_k}: {raw_hits}/{positive_count}; после порога: {filtered_hits}/{positive_count}.")
    print(f"Без эталонного факта: {raw_unmatched}/{raw_total} чанков; "
          f"после порога: {filtered_unmatched}/{filtered_total}.")
    print(f"Пустой контекст для вопросов без ответа: {empty_negatives}/{len(CASES) - positive_count}. "
          f"Пропущен контекст без ответа: {passed_without_evidence}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценка выдачи Weaviate по размеченным вопросам.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
    args = parser.parse_args()
    if args.top_k < 1 or not 0 <= args.max_distance <= 2:
        parser.error("Требуется top-k >= 1 и 0 <= max-distance <= 2.")

    try:
        import weaviate

        from .embedder import Embedder
        from .weaviate_store import DEFAULT_COLLECTION
    except ModuleNotFoundError:
        parser.exit(1, "Установите зависимости из rag/requirements.txt.\n")
    if not os.getenv("OPENAI_API_KEY"):
        parser.exit(1, "Задайте OPENAI_API_KEY для получения embeddings.\n")

    name = os.getenv("RAG_WEAVIATE_COLLECTION", DEFAULT_COLLECTION)
    try:
        with weaviate.connect_to_local() as client:
            if not client.collections.exists(name):
                parser.exit(1, f"Коллекция {name} отсутствует. Сначала запустите python3 -m rag.index.\n")
            with Embedder() as embedder:
                evaluate(client.collections.use(name), embedder, args.top_k, args.max_distance)
    except Exception as error:
        parser.exit(1, f"Оценка не завершена ({type(error).__name__}).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
