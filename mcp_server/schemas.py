from datetime import date

from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str
    label: str
    published: date | None = None
    url: str | None = None


class CitedFact(BaseModel):
    text: str
    source_ids: list[str]


class CitedFacts(BaseModel):
    """Facts that passed the critic, with the sources behind them."""

    facts: list[CitedFact] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    # What is missing or uncertain. Always worth telling the user.
    notes: list[str] = Field(default_factory=list)


class ResearchAnswer(BaseModel):
    status: str
    message: str = ""
    report: str = ""


class CompanyCoverage(BaseModel):
    company: str
    fiscal_years: dict[int, date] = Field(default_factory=dict)
    latest_price: date | None = None


class Coverage(BaseModel):
    companies: list[CompanyCoverage]
