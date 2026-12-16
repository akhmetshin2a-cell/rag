from dataclasses import asdict
from uuid import NAMESPACE_URL, uuid5

from weaviate.classes.config import Configure, DataType, Property, VectorDistances

from .schemas import Chunk

DEFAULT_COLLECTION = "KnowledgeChunk"


def get_or_create_collection(client, name: str):
    if not client.collections.exists(name):
        return client.collections.create(
            name=name,
            vector_config=Configure.Vectors.self_provided(
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=VectorDistances.COSINE,
                )
            ),
            properties=[
                Property(name=field, data_type=DataType.TEXT)
                for field in ("document_id", "source_name", "chunk_id", "text")
            ],
        )
    return client.collections.use(name)


def store_chunks(collection, chunks: list[Chunk], vectors: list[list[float]]) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("Количество чанков и векторов должно совпадать.")

    records = [
        (uuid5(NAMESPACE_URL, f"rag:{chunk.chunk_id}"), asdict(chunk), vector)
        for chunk, vector in zip(chunks, vectors)
    ]
    for object_id, properties, vector in records:
        if collection.data.exists(object_id):
            collection.data.replace(uuid=object_id, properties=properties, vector=vector)
        else:
            collection.data.insert(uuid=object_id, properties=properties, vector=vector)

    for object_id, properties, vector in records:
        stored = collection.query.fetch_object_by_id(object_id, include_vector=True)
        if (
            stored is None
            or any(stored.properties.get(key) != value for key, value in properties.items())
            or len(stored.vector.get("default", [])) != len(vector)
        ):
            raise RuntimeError(f"Не удалось подтвердить запись чанка {properties['chunk_id']}.")
    return len(records)
