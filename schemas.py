from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, model_validator


SUMMARY_MAX_LENGTH = 240
INTENT_MAX_LENGTH = 120
KEY_POINT_COUNT = 3
RESPONSE_MAX_LENGTH = 280
DETAIL_MAX_LENGTH = 200

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SummaryText = Annotated[NonEmptyText, Field(max_length=SUMMARY_MAX_LENGTH)]
IntentText = Annotated[NonEmptyText, Field(max_length=INTENT_MAX_LENGTH)]
DetailText = Annotated[NonEmptyText, Field(max_length=DETAIL_MAX_LENGTH)]
KeyPoints = Annotated[
    list[DetailText], Field(min_length=KEY_POINT_COUNT, max_length=KEY_POINT_COUNT)
]
AnswerText = Annotated[NonEmptyText, Field(max_length=RESPONSE_MAX_LENGTH)]

Category = Literal["support", "feedback", "complaint", "sales", "general_question"]
Sentiment = Literal["positive", "neutral", "negative"]


class StageResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Meaning(StageResult):
    meaning: SummaryText
    goal: IntentText
    important_details: list[DetailText] = Field(min_length=1, max_length=5)


class RequestClassification(StageResult):
    category: Category
    intent: IntentText
    sentiment: Sentiment


class StructuredFields(StageResult):
    summary: SummaryText
    key_points: KeyPoints


class AnalysisResult(StageResult):
    summary: SummaryText
    category: Category
    intent: IntentText
    sentiment: Sentiment
    key_points: KeyPoints
    final_answer: AnswerText


class FinalAnswer(StageResult):
    final_answer: AnswerText


class AnswerCheck(StageResult):
    contradictions: list[DetailText] = Field(max_length=4)
    missing_details: list[DetailText] = Field(max_length=4)
    final_answer: AnswerText

    @model_validator(mode="after")
    def check_against_draft(self, info: ValidationInfo) -> "AnswerCheck":
        draft = (info.context or {}).get("draft_answer")
        if draft is None:
            return self
        has_issues = bool(self.contradictions or self.missing_details)
        changed = self.final_answer != draft
        if has_issues and not changed:
            raise ValueError("найдены замечания, исправленный ответ отсутствует")
        if changed and not has_issues:
            raise ValueError("ответ изменён, но списки замечаний пусты")
        return self
