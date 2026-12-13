import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError

from llm_client import LLMClient
from pipeline import process_text
from prompts import DEFAULT_PROMPT, PROMPTS
from utils import describe_error


PROJECT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Анализ текста с помощью LLM")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="текст для анализа")
    source.add_argument("--file", type=Path, help="UTF-8-файл с текстом")
    source.add_argument("--stdin", action="store_true", help="читать текст из stdin")
    source.add_argument(
        "--demo",
        nargs="*",
        metavar="ИМЯ",
        help="обработать все примеры или перечисленные по имени файла без .txt",
    )
    parser.add_argument(
        "--prompt",
        choices=PROMPTS,
        default=DEFAULT_PROMPT,
        help="вариант промпта (по умолчанию %(default)s)",
    )
    args = parser.parse_args()
    is_demo = args.demo is not None
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        if is_demo:
            examples = {
                path.stem: path for path in sorted((PROJECT_DIR / "examples").glob("*.txt"))
            }
            if not examples:
                raise ValueError("В папке examples нет тестовых текстов.")
            unknown = set(args.demo) - examples.keys()
            if unknown:
                raise ValueError(f"Неизвестные demo-примеры: {', '.join(sorted(unknown))}.")
            inputs = {
                name: examples[name].read_text(encoding="utf-8") for name in args.demo or examples
            }
        elif args.file is not None:
            inputs = {"result": args.file.read_text(encoding="utf-8")}
        elif args.stdin:
            inputs = {"result": sys.stdin.read()}
        else:
            inputs = {"result": args.text}

        load_dotenv(PROJECT_DIR / ".env")
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key:
            raise ValueError("Укажите OPENAI_API_KEY в окружении или в файле llm/.env.")
        client = LLMClient(
            api_key=key,
            model=os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini",
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        )
        failed = False
        try:
            results = {}
            for name, text in inputs.items():
                logger.info("Обработка %s", name)
                try:
                    result = process_text(text, client, prompt_variant=args.prompt)
                except (APIError, ValueError) as error:
                    if not is_demo:
                        raise
                    message = describe_error(error)
                    logger.error("%s — %s", name, message)
                    results[name] = {"error": message}
                    failed = True
                    continue
                results[name] = result.model_dump()
        finally:
            client.close()

        output = results if is_demo else results["result"]
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return int(failed)
    except (APIError, OSError, ValueError) as error:
        logger.error("%s", describe_error(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
