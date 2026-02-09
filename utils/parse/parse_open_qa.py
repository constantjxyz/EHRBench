


from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, model_validator

TaskType = Literal["prognosis", "diagnosis", "prescription", "treatment"]


class OpenQARecord(BaseModel):
    record_type: Literal["open_question"] = "open_question"

    sample_id: str
    base_question_id: str
    relation_id: str
    task: TaskType
    version: int  # 1..3

    # traceability
    entity_1: str
    entity_2: str
    relation: str

    open_question: str
    answer: str
    reason: str  # shared reason

    @model_validator(mode="after")
    def _sanity(self):
        required = [
            "sample_id", "base_question_id", "relation_id", "task", "version",
            "entity_1", "entity_2", "relation", "open_question", "answer", "reason",
        ]
        for k in required:
            v = getattr(self, k, None)
            if v is None or (isinstance(v, str) and not v.strip()):
                raise ValueError(f"Empty field: {k}")

        if not (1 <= int(self.version) <= 3):
            raise ValueError("version must be 1..3")

        # if self.answer.strip() != self.entity_1.strip():
        #     raise ValueError("Answer must equal entity_1")

        return self
