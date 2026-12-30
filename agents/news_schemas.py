from datetime import date

from pydantic import BaseModel, Field

from agents.schemas import AgentResearchRequest


class NewsAgentRequest(AgentResearchRequest):
    start_date: date
    end_date: date
    top_k: int = Field(default=5, ge=1, le=20)


class NewsItem(BaseModel):
    article_id: str
    ticker: str
    # "sec_filing" or "company_announcement"
    kind: str
    title: str
    published_date: date
    source_name: str
    source_url: str


class NewsAgentResponse(BaseModel):
    question: str
    tickers: list[str]
    as_of: date
    status: str
    items: list[NewsItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    latency_ms: float = 0
