import os
from math import isfinite

from openai import OpenAI

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 64


class Embedder:
    def __init__(self) -> None:
        self.model = os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self.client = OpenAI(timeout=30.0)

    def __enter__(self) -> "Embedder":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.client.close()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        dimension = None
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            response = self.client.embeddings.create(model=self.model, input=batch)
            items = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in items] != list(range(len(batch))):
                raise ValueError("Embedding API вернул неполный или некорректный набор векторов.")
            for item in items:
                vector = item.embedding
                if dimension is None:
                    dimension = len(vector)
                if not vector or len(vector) != dimension or not all(map(isfinite, vector)):
                    raise ValueError("Embedding API вернул некорректный вектор.")
                vectors.append(vector)
        return vectors
