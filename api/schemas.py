from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from agents.supervisor_schemas import SupervisorRequest
from api.jobs import JobStatus


class ResearchInput(SupervisorRequest):
    # Today, unless the caller asks for an earlier cutoff.
    as_of: date = Field(default_factory=date.today)

    @field_validator("as_of")
    @classmethod
    def not_in_the_future(cls, value):
        if value > date.today():
            raise ValueError("The cutoff date can't be in the future")
        return value


class JobView(BaseModel):
    id: str
    status: JobStatus
    question: str
    created_at: datetime
    finished_at: datetime | None = None
    progress: list[str] = Field(default_factory=list)
    error: str | None = None
    # The finished research, once status is "done".
    result: dict[str, Any] | None = None


class Health(BaseModel):
    status: str
    missing: list[str] = Field(default_factory=list)
