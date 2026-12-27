# Copyright (c) 2026 MNKT
from enum import Enum, StrEnum

MAX_S3_BUCKET_LENGTH = 63
MAX_S3_KEY_LENGTH = 1024
SEP_AND_PREFIX_LENGTH = 5
MAX_STORAGE_PATH_LENGTH = SEP_AND_PREFIX_LENGTH + MAX_S3_BUCKET_LENGTH + MAX_S3_KEY_LENGTH

# LLM calls a run may make before the step-limit hand-off turn: TaskEnvelope.max_tool_iterations' default.
DEFAULT_MAX_TOOL_ITERATIONS = 10
# The spec's upper bound on max_tool_iterations (wyc6k-spec ADR-009).
MAX_TOOL_ITERATIONS_LIMIT = 200


class IntegerEnumWithChoices(int, Enum):
    @classmethod
    def choices(cls) -> tuple[tuple[int, str], ...]:
        return tuple((e.value, str(e.value)) for e in cls)

    @classmethod
    def values(cls) -> tuple:
        return tuple(e.value for e in cls)


class StringEnumWithChoices(StrEnum):
    @classmethod
    def choices(cls) -> tuple[tuple[str, str], ...]:
        return tuple((str(e.value), str(e.value)) for e in cls)

    @classmethod
    def values(cls) -> tuple:
        return tuple(e.value for e in cls)
