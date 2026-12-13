import json
import unittest
from typing import get_args
from unittest.mock import Mock

from llm_client import LLMClient
from pipeline import MAX_JSON_LENGTH, process_text
from prompts import ROUTE_INSTRUCTIONS
from schemas import Category


SOURCE = "Письмо подтверждения не пришло. Спам уже проверен."
MEANING = {
    "meaning": "Письмо подтверждения не пришло.",
    "goal": "Получить письмо для подтверждения адреса.",
    "important_details": ["Спам уже проверен."],
}
CLASSIFICATION = {
    "category": "support",
    "intent": "Получить письмо для подтверждения адреса.",
    "sentiment": "neutral",
}
FIELDS = {
    "summary": "Письма нет даже в спаме.",
    "key_points": ["Адрес изменён.", "Письма нет.", "Спам уже проверен."],
}
DRAFT = {"final_answer": "Проверьте папку «Спам»."}
CORRECTED = "Запросите письмо повторно в профиле."
REVIEW = {
    "contradictions": ["Пользователь уже проверил спам."],
    "missing_details": [],
    "final_answer": CORRECTED,
}


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.client = Mock(spec=LLMClient)

    def set_responses(self, *responses):
        self.client.complete.side_effect = [
            json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
            for value in responses
        ]

    def test_chain_passes_validated_stage_outputs_forward(self):
        self.set_responses(MEANING, CLASSIFICATION, FIELDS, DRAFT, REVIEW)

        with self.assertLogs("pipeline", level="INFO") as logs:
            result = process_text(SOURCE, self.client)

        self.assertEqual(
            result.model_dump(), CLASSIFICATION | FIELDS | {"final_answer": CORRECTED}
        )
        self.assertEqual(self.client.complete.call_count, 5)
        first, second, third, fourth, fifth = self.client.complete.call_args_list
        contexts = []
        for call in (first, second, third, fourth, fifth):
            _, _, context = call.args[1].partition("<input>\n")
            contexts.append(json.loads(context.split("\n</input>")[0]))
        self.assertEqual(contexts[0]["source"], SOURCE)
        self.assertEqual(contexts[1]["meaning"], MEANING)
        self.assertEqual(contexts[2]["classification"], CLASSIFICATION)
        self.assertEqual(contexts[3]["analysis"], CLASSIFICATION | FIELDS)
        self.assertEqual(contexts[3]["meaning"], MEANING)
        self.assertEqual(contexts[4]["draft_answer"], DRAFT["final_answer"])
        self.assertEqual(contexts[4]["source"], SOURCE)
        for stage in range(1, 6):
            self.assertTrue(any(f"{stage}/5" in message for message in logs.output))
        self.assertTrue(any("Принята исправленная версия" in message for message in logs.output))

    def test_chain_keeps_the_draft_after_repairing_inconsistent_review(self):
        review = {"contradictions": [], "missing_details": [], "final_answer": CORRECTED}
        repaired_review = review | DRAFT
        self.set_responses(MEANING, CLASSIFICATION, FIELDS, DRAFT, review, repaired_review)

        self.assertEqual(process_text(SOURCE, self.client).final_answer, DRAFT["final_answer"])
        self.assertIn("списки замечаний пусты", self.client.complete.call_args.args[1])

    def test_category_selects_only_its_route(self):
        self.assertEqual(set(ROUTE_INSTRUCTIONS), set(get_args(Category)))
        for category, instruction in ROUTE_INSTRUCTIONS.items():
            with self.subTest(category=category):
                data = CLASSIFICATION | {"category": category}
                self.set_responses(MEANING, data, FIELDS, DRAFT, REVIEW)
                self.client.complete.reset_mock()

                self.assertEqual(process_text(SOURCE, self.client).category, category)

                final_prompt = self.client.complete.call_args_list[3].args[1]
                routes = [route for route in ROUTE_INSTRUCTIONS.values() if route in final_prompt]
                self.assertEqual(routes, [instruction])

    def test_invalid_stage_stops_the_chain(self):
        no_goal = {key: value for key, value in MEANING.items() if key != "goal"}
        cases = [
            (("{",), "1/5.*невалидный JSON"),
            ((no_goal,), "1/5.*отсутствует обязательное поле goal"),
            ((MEANING, CLASSIFICATION | {"category": 123}), "2/5.*неверный тип данных"),
            ((MEANING, CLASSIFICATION | {"category": "weather"}), "2/5.*недопустимое значение"),
            ((MEANING, CLASSIFICATION, FIELDS | {"key_points": "строка"}), "3/5.*ожидается массив"),
            ((MEANING, CLASSIFICATION, FIELDS, {"final_answer": 123}), "4/5.*ожидается строка"),
            ((MEANING, CLASSIFICATION, FIELDS, DRAFT, REVIEW | {"missing_details": 1}),
             "5/5.*ожидается массив"),
        ]
        for responses, message in cases:
            with self.subTest(message=message):
                self.set_responses(*responses, responses[-1])
                self.client.complete.reset_mock()
                with self.assertRaisesRegex(ValueError, message):
                    process_text(SOURCE, self.client)
                self.assertEqual(self.client.complete.call_count, len(responses) + 1)

    def test_fallback_repairs_bad_answers_and_continues_to_review(self):
        cases = [
            ("   ", "пустой ответ"),
            ("Обычный текст вместо объекта", "невалидный JSON"),
            ("{}", "отсутствует обязательное поле final_answer"),
            ({"final_answer": "я" * 281}, "лимит 280 символов"),
            ("x" * (MAX_JSON_LENGTH + 1), f"лимит JSON {MAX_JSON_LENGTH} символов"),
        ]
        clean_review = {"contradictions": [], "missing_details": []} | DRAFT
        for bad_answer, reason in cases:
            with self.subTest(reason=reason):
                self.client.complete.reset_mock()
                self.set_responses(MEANING, CLASSIFICATION, FIELDS, bad_answer, DRAFT, clean_review)
                with self.assertLogs("pipeline", level="WARNING") as logs:
                    result = process_text(SOURCE, self.client)
                self.assertEqual(result.final_answer, DRAFT["final_answer"])
                first, fallback = self.client.complete.call_args_list[3:5]
                self.assertEqual(first.kwargs["response_format"], fallback.kwargs["response_format"])
                self.assertTrue(fallback.args[1].startswith(first.args[1]))
                self.assertIn(reason, fallback.args[1])
                self.assertTrue(any("резервный запрос" in message for message in logs.output))
                self.assertEqual(self.client.complete.call_count, 6)

    def test_flagged_answer_requires_a_correction(self):
        review = REVIEW | DRAFT
        self.set_responses(MEANING, CLASSIFICATION, FIELDS, DRAFT, review, review)

        with self.assertRaisesRegex(ValueError, "5/5.*исправленный ответ отсутствует"):
            process_text(SOURCE, self.client)
