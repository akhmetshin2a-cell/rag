from openai import APIConnectionError, APIError, APIStatusError


def describe_error(error: Exception) -> str:
    if isinstance(error, APIStatusError):
        return f"API вернул HTTP {error.status_code}."
    if isinstance(error, APIConnectionError):
        return "Не удалось подключиться к LLM API или дождаться ответа."
    if isinstance(error, APIError):
        return "Ошибка ответа LLM API."
    return str(error)
