from pydantic import BaseModel


class Evidence(BaseModel):
    chunk_id: str
    quote: str


class ModelAnswer(BaseModel):
    answer: str
    evidence: list[Evidence]


class Source(Evidence):
    source_name: str


class RagAnswer(BaseModel):
    answer: str
    sources: list[Source]
