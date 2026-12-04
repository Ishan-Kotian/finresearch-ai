from typing import Any, TypedDict

from agents.sec_schemas import (
    SECResearchRequest,
    SECResearchResponse,
)


class SECResearchState(TypedDict):

    request_id: str

    request: SECResearchRequest

    tickers: list[str]

    status: str

    raw_result: Any

    response: SECResearchResponse | None

    warnings: list[str]
