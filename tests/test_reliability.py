import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from openai import APIStatusError, OpenAI

import main
from llm_client import LLMClient
from schemas import AnalysisResult


RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "example", "schema": {"type": "object"}},
}


def build_client(handler):
    transport = httpx.MockTransport(handler)
    with patch(
        "llm_client.OpenAI",
        side_effect=lambda **kwargs: OpenAI(**kwargs, http_client=httpx.Client(transport=transport)),
    ):
        return LLMClient("test-key", "test-model", "http://test.invalid/v1")


class APIRecoveryTest(unittest.TestCase):
    def test_transient_http_error_and_timeout_recover_with_backoff(self):
        requests = []

        def handler(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(503, json={"error": {"message": "Unavailable"}})
            if len(requests) == 2:
                raise httpx.ReadTimeout("Timeout", request=request)
            return httpx.Response(
                200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
            )

        client = build_client(handler)
        self.addCleanup(client.close)
        with patch("llm_client.sleep") as sleep, self.assertLogs("llm_client", "WARNING") as logs:
            self.assertEqual(client.complete("System", "Input", RESPONSE_FORMAT), "{}")
        self.assertEqual(len(requests), 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.5, 1.0])
        self.assertIn("HTTP 503", logs.output[0])
        self.assertIn("тайм-аут", logs.output[1])

    def test_retry_limit_and_permanent_failures(self):
        for status, code, attempts in [(503, None, 3), (401, None, 1), (429, "insufficient_quota", 1)]:
            with self.subTest(status=status, code=code):
                requests = []

                def handler(request):
                    requests.append(request)
                    return httpx.Response(status, json={"error": {"message": "Fault", "code": code}})

                client = build_client(handler)
                try:
                    with patch("llm_client.sleep"):
                        with self.assertRaises(APIStatusError):
                            client.complete("System", "Input", RESPONSE_FORMAT)
                finally:
                    client.close()
                self.assertEqual(len(requests), attempts)


class DemoCLITest(unittest.TestCase):
    def test_single_failed_input_reports_error_without_json_output(self):
        response = httpx.Response(503, request=httpx.Request("POST", "http://test.invalid"))
        error = APIStatusError("Unavailable", response=response, body=None)
        with (
            patch("sys.argv", ["main.py", "--text", "Проверка"]),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
            patch("main.LLMClient"),
            patch("main.process_text", side_effect=error),
            contextlib.redirect_stdout(io.StringIO()) as output,
            self.assertLogs("main", level="ERROR") as logs,
        ):
            code = main.main()

        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("HTTP 503", logs.output[0])

    def test_demo_outputs_successes_after_a_failed_example(self):
        result = AnalysisResult(
            summary="Резюме",
            category="support",
            intent="Восстановить доступ",
            sentiment="neutral",
            key_points=["Первое", "Второе", "Третье"],
            final_answer="Ответ",
        )
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            examples = root / "examples"
            examples.mkdir()
            (examples / "01_bad.txt").write_text("Первый", encoding="utf-8")
            (examples / "02_ok.txt").write_text("Второй", encoding="utf-8")
            with (
                patch.object(main, "PROJECT_DIR", root),
                patch("sys.argv", ["main.py", "--demo"]),
                patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
                patch("main.LLMClient"),
                patch("main.process_text", side_effect=[ValueError("невалидный JSON"), result]),
                contextlib.redirect_stdout(io.StringIO()) as output,
                self.assertLogs("main", level="ERROR") as logs,
            ):
                code = main.main()

        self.assertEqual(code, 1)
        self.assertEqual(
            json.loads(output.getvalue()),
            {"01_bad": {"error": "невалидный JSON"}, "02_ok": result.model_dump()},
        )
        self.assertIn("01_bad", logs.output[0])

    def test_demo_runs_selected_examples_in_requested_order(self):
        names = ["05_delivery_complaint", "03_support_request"]
        with (
            patch("sys.argv", ["main.py", "--demo", *names]),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}),
            patch("main.LLMClient"),
            patch("main.process_text") as process_text,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            process_text.return_value.model_dump.return_value = {"final_answer": "Ответ"}
            code = main.main()

        self.assertEqual(code, 0)
        self.assertEqual(list(json.loads(output.getvalue())), names)
        self.assertEqual(
            [call.args[0] for call in process_text.call_args_list],
            [
                (main.PROJECT_DIR / "examples" / f"{name}.txt").read_text(encoding="utf-8")
                for name in names
            ],
        )

    def test_demo_rejects_an_unknown_name_before_calling_api(self):
        with (
            patch("sys.argv", ["main.py", "--demo", "missing_example"]),
            patch("main.LLMClient") as client,
            contextlib.redirect_stdout(io.StringIO()) as output,
            self.assertLogs("main", level="ERROR") as logs,
        ):
            code = main.main()

        self.assertEqual(code, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("missing_example", logs.output[0])
        client.assert_not_called()
