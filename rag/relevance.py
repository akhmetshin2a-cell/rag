from .schemas import RetrievedChunk

# Начальное значение для косинусного расстояния. Калибруется на корпусе.
DEFAULT_MAX_DISTANCE = 0.45


def select_context(
    chunks: list[RetrievedChunk], max_distance: float = DEFAULT_MAX_DISTANCE
) -> list[RetrievedChunk]:
    if not 0 <= max_distance <= 2:
        raise ValueError("max-distance должен быть в диапазоне от 0 до 2.")
    return [chunk for chunk in chunks if 0 <= chunk.distance <= max_distance]
