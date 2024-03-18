import json
from dataclasses import dataclass, field, is_dataclass
from uuid import uuid4

from llama_cpp.llama_types import CompletionUsage


@dataclass(frozen=True)
class ModelUsage:

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "ModelUsage") -> "ModelUsage":
        return ModelUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )

    def __sub__(self, other: "ModelUsage") -> "ModelUsage":
        return ModelUsage(
            prompt_tokens=self.prompt_tokens - other.prompt_tokens,
            completion_tokens=self.completion_tokens - other.completion_tokens,
            total_tokens=self.total_tokens - other.total_tokens,
        )


@dataclass(frozen=True)
class Prompt:
    content: str
    score: float
    gen: int
    usage: ModelUsage
    id: str = field(default_factory=lambda: uuid4().hex)
    meta: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return self.content

    def __hash__(self) -> int:
        return (
            hash(self.content)
            + hash(self.score)
            + hash(self.gen)
            + hash(frozenset(self.meta.items()))
        )


class EvoTypeEncoder(json.JSONEncoder):
    def default(self, obj):
        if is_dataclass(obj):
            return obj.__dict__
        return json.JSONEncoder.default(self, obj)
