import argparse
import logging
import os

from pydantic import ValidationError

from .answer_schemas import ModelAnswer, RagAnswer, Source
from .prompts import BASELINE_PROMPT, grounded_messages
from .relevance import DEFAULT_MAX_DISTANCE, select_context
from .retriever import DEFAULT_TOP_K, retrieve
from .schemas import RetrievedChunk

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
INSUFFICIENT_CONTEXT = "В найденных фрагментах недостаточно подтверждённых данных для ответа."
logger = logging.getLogger(__name__)


def generate_answer(
    question: str, chunks: list[RetrievedChunk], chat_client, model: str
) -> RagAnswer:
    fallback = RagAnswer(answer=INSUFFICIENT_CONTEXT, sources=[])
    if not chunks:
        return fallback

    completion = chat_client.chat.completions.create(
        model=model,
        messages=grounded_messages(question, chunks),
        response_format={"type": "json_object"},
    )
    try:
        draft = ModelAnswer.model_validate_json(completion.choices[0].message.content or "")
    except (IndexError, ValidationError):
        logger.warning("Модель не вернула ответ в ожидаемом формате.")
        return fallback

    if not draft.answer.strip() or not draft.evidence:
        return fallback

    retrieved = {chunk.chunk_id: chunk for chunk in chunks}
    sources = []
    seen = set()
    for evidence in draft.evidence:
        chunk = retrieved.get(evidence.chunk_id)
        quote = evidence.quote.strip()
        if chunk is None or not quote or quote not in chunk.text:
            logger.warning("Ответ модели содержит неподтверждённую ссылку или цитату.")
            return fallback
        key = (chunk.chunk_id, quote)
        if key not in seen:
            sources.append(Source(chunk_id=chunk.chunk_id, source_name=chunk.source_name, quote=quote))
            seen.add(key)

    return RagAnswer(answer=draft.answer.strip(), sources=sources)


def answer_question(
    question: str,
    collection,
    embedder,
    chat_client,
    model: str,
    top_k: int = DEFAULT_TOP_K,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> RagAnswer:
    chunks = retrieve(question, collection, embedder, top_k)
    return generate_answer(question.strip(), select_context(chunks, max_distance), chat_client, model)


def answer_without_retrieval(question: str, chat_client, model: str) -> str:
    completion = chat_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": BASELINE_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return (completion.choices[0].message.content or "").strip() if completion.choices else ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Ответы по базе знаний с проверяемыми источниками.")
    parser.add_argument("questions", nargs="*", help="Один или несколько вопросов, каждый в кавычках")
    parser.add_argument("--demo", action="store_true", help="Задать восемь проверочных вопросов из учебного корпуса")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Сколько чанков искать")
    parser.add_argument(
        "--max-distance", type=float, default=DEFAULT_MAX_DISTANCE,
        help="Максимальное косинусное расстояние для передачи чанка в LLM",
    )
    parser.add_argument("--compare", action="store_true", help="Показать также ответ без retrieval")
    args = parser.parse_args()
    if args.demo:
        if args.questions:
            parser.error("Используйте либо --demo, либо собственные вопросы.")
        from .evaluate_retrieval import CASES

        questions = [case.question for case in CASES]
    else:
        questions = [question.strip() for question in args.questions]
        if not questions or not all(questions):
            parser.error("Введите хотя бы один непустой вопрос или используйте --demo.")
    if args.top_k < 1:
        parser.error("--top-k должен быть положительным.")
    if not 0 <= args.max_distance <= 2:
        parser.error("--max-distance должен быть в диапазоне от 0 до 2.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        import weaviate
        from openai import OpenAI

        from .embedder import Embedder
        from .weaviate_store import DEFAULT_COLLECTION
    except ModuleNotFoundError:
        logger.error("Установите зависимости командой python3 -m pip install -r rag/requirements.txt.")
        return 1

    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Для обращения к API задайте OPENAI_API_KEY.")
        return 1

    name = os.getenv("RAG_WEAVIATE_COLLECTION", DEFAULT_COLLECTION)
    model = os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    try:
        with weaviate.connect_to_local() as client:
            if not client.collections.exists(name):
                logger.error("Коллекция %s отсутствует. Сначала запустите python3 -m rag.index.", name)
                return 1
            collection = client.collections.use(name)
            with Embedder() as embedder, OpenAI(timeout=30.0) as chat_client:
                for question in questions:
                    result = answer_question(
                        question, collection, embedder, chat_client, model,
                        top_k=args.top_k, max_distance=args.max_distance,
                    )
                    print(f"\nВопрос: {question}\nС retrieval: {result.answer}")
                    if result.sources:
                        print("Источники:")
                    for source in result.sources:
                        print(f"- {source.source_name} [{source.chunk_id}] — «{source.quote}»")
                    if args.compare:
                        baseline = answer_without_retrieval(question, chat_client, model)
                        print(f"Без retrieval: {baseline or 'Модель вернула пустой ответ.'}")
    except Exception as error:
        logger.error("Пайплайн не завершён (%s).", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
