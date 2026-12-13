import logging
from time import sleep

from openai import APIConnectionError, APIStatusError, OpenAI
from openai.types import ResponseFormatJSONSchema


logger = logging.getLogger(__name__)
MAX_API_ATTEMPTS = 3


class LLMClient:
    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        self.model = model
        self._api = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0, max_retries=0)

    def complete(
        self, system_prompt: str, text: str, response_format: ResponseFormatJSONSchema
    ) -> str:
        for attempt in range(1, MAX_API_ATTEMPTS + 1):
            try:
                completion = self._api.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text},
                    ],
                    response_format=response_format,
                )
                if not completion.choices:
                    return ""
                return completion.choices[0].message.content or ""
            except APIConnectionError:
                if attempt == MAX_API_ATTEMPTS:
                    raise
                reason = "ошибка соединения или тайм-аут"
            except APIStatusError as error:
                status = error.status_code
                retryable = status in (408, 409, 429) or 500 <= status < 600
                if (
                    not retryable
                    or error.code == "insufficient_quota"
                    or attempt == MAX_API_ATTEMPTS
                ):
                    raise
                reason = f"HTTP {status}"

            delay = 0.5 * 2 ** (attempt - 1)
            logger.warning(
                "Сбой LLM API (%s), попытка %d/%d через %.1f с",
                reason,
                attempt + 1,
                MAX_API_ATTEMPTS,
                delay,
            )
            sleep(delay)

    def close(self) -> None:
        self._api.close()
