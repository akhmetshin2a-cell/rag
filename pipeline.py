import logging
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from llm_client import LLMClient
from prompts import (
    CLASSIFICATION_RULES,
    CLASSIFY_PROMPT,
    DEFAULT_PROMPT,
    FALLBACK_PROMPT,
    FIELD_RULES,
    FINAL_ANSWER_PROMPT,
    MEANING_PROMPT,
    PROMPTS,
    ROUTE_INSTRUCTIONS,
    SELF_CHECK_PROMPT,
    build_stage_input,
)
from schemas import (
    AnalysisResult,
    AnswerCheck,
    FinalAnswer,
    Meaning,
    RequestClassification,
    StructuredFields,
)


logger = logging.getLogger(__name__)

Result = TypeVar("Result", bound=BaseModel)
MAX_JSON_LENGTH = 16_384


class InvalidModelResponse(ValueError):
    pass

TYPE_DESCRIPTIONS = {
    "model_type": "объект",
    "list_type": "массив",
    "string_type": "строка",
}


def process_text(
    text: str, client: LLMClient, *, prompt_variant: str = DEFAULT_PROMPT
) -> AnalysisResult:
    text = text.strip()
    if not text:
        raise ValueError("Введите непустой текст.")

    logger.info("Входной текст — %d символов, промпт %s", len(text), prompt_variant)
    meaning = _request_result(
        client,
        MEANING_PROMPT,
        build_stage_input(source=text, instruction="Extract the goal and important source facts."),
        Meaning,
        stage="1/5 Извлечение смысла",
    )
    meaning_data = meaning.model_dump()
    logger.info("Извлечено деталей — %d", len(meaning.important_details))

    classification = _request_result(
        client,
        CLASSIFY_PROMPT,
        build_stage_input(
            source=text,
            meaning=meaning_data,
            instruction=CLASSIFICATION_RULES,
        ),
        RequestClassification,
        stage="2/5 Классификация запроса",
    )
    classification_data = classification.model_dump()
    logger.info(
        "Выбран маршрут %s, тональность %s", classification.category, classification.sentiment
    )

    fields = _request_result(
        client,
        FIELD_RULES,
        build_stage_input(
            source=text,
            meaning=meaning_data,
            classification=classification_data,
            instruction=PROMPTS[prompt_variant],
        ),
        StructuredFields,
        stage="3/5 Сборка структуры",
    )
    analysis = fields.model_dump() | classification_data
    logger.info("Проверено ключевых мыслей — %d", len(fields.key_points))

    route_instructions = ROUTE_INSTRUCTIONS[classification.category]
    answer = _request_result(
        client,
        FINAL_ANSWER_PROMPT,
        build_stage_input(
            source=text,
            meaning=meaning_data,
            analysis=analysis,
            instruction=route_instructions,
        ),
        FinalAnswer,
        stage="4/5 Генерация ответа",
    )

    review = _request_result(
        client,
        SELF_CHECK_PROMPT,
        build_stage_input(
            source=text,
            goal=classification.intent,
            draft_answer=answer.final_answer,
            instruction=(
                f"Инструкция маршрута для исправленного ответа: {route_instructions}\n"
                "Сначала укажи замечания к draft_answer по source. Затем верни JSON."
            ),
        ),
        AnswerCheck,
        stage="5/5 Самопроверка",
        validation_context={"draft_answer": answer.final_answer},
    )
    has_issues = bool(review.contradictions or review.missing_details)
    logger.info(
        "Самопроверка завершена, противоречий — %d, пропущенных деталей — %d",
        len(review.contradictions),
        len(review.missing_details),
    )
    if has_issues:
        logger.info("Принята исправленная версия ответа")
    return AnalysisResult(**analysis, final_answer=review.final_answer)


def _request_result(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    schema: type[Result],
    *,
    stage: str,
    validation_context: dict[str, object] | None = None,
) -> Result:
    logger.info("%s", stage)
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": True,
            "schema": schema.model_json_schema(),
        },
    }
    response = client.complete(system_prompt, user_prompt, response_format=response_format)
    try:
        return _parse_result(response, schema, stage, validation_context)
    except InvalidModelResponse as error:
        logger.warning("%s Запускаю резервный запрос.", error)
        fallback_prompt = user_prompt + "\n\n" + FALLBACK_PROMPT.format(reason=error)
    response = client.complete(system_prompt, fallback_prompt, response_format=response_format)
    return _parse_result(response, schema, stage, validation_context)


def _parse_result(
    response: str,
    schema: type[Result],
    stage: str,
    validation_context: dict[str, object] | None,
) -> Result:
    if len(response) > MAX_JSON_LENGTH:
        raise InvalidModelResponse(
            f"{stage} — ответ слишком длинный, лимит JSON {MAX_JSON_LENGTH} символов."
        )
    if not response.strip():
        raise InvalidModelResponse(f"{stage} — модель вернула пустой ответ.")

    try:
        return schema.model_validate_json(response, context=validation_context)
    except ValidationError as error:
        details = []
        for issue in error.errors():
            kind = issue["type"]
            location = ".".join(map(str, issue["loc"])) or "ответ"
            if kind == "json_invalid":
                raise InvalidModelResponse(f"{stage} — модель вернула невалидный JSON.") from error
            if kind == "missing":
                details.append(f"отсутствует обязательное поле {location}")
            elif kind in TYPE_DESCRIPTIONS or (
                kind == "literal_error" and not isinstance(issue["input"], str)
            ):
                expected = TYPE_DESCRIPTIONS.get(kind, "строка")
                details.append(f"неверный тип данных для «{location}», ожидается {expected}")
            elif kind == "literal_error":
                details.append(f"недопустимое значение поля {location}")
            elif kind == "extra_forbidden":
                details.append("найдено лишнее поле")
            elif kind == "string_too_long":
                limit = issue["ctx"]["max_length"]
                details.append(f"поле {location} слишком длинное, лимит {limit} символов")
            elif kind == "value_error" and not issue["loc"]:
                details.append(str(issue["ctx"]["error"]))
            else:
                details.append(f"поле {location} не прошло проверку ({issue['msg']})")
        raise InvalidModelResponse(f"{stage} — " + "; ".join(details) + ".") from error
