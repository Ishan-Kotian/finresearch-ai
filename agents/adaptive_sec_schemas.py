from pydantic import BaseModel, Field, ConfigDict

from agents.sec_schemas import SECResearchResponse


class SECResearchAttempt(BaseModel):

    ticker: str

    mode: str

    question: str

    status: str

    accepted_claims: int = 0

    latency_ms: float = 0


class AdaptiveSECTelemetry(BaseModel):

    total_attempts: int = 0

    fast_attempts: int = 0

    deep_attempts: int = 0

    recovered_companies: int = 0

    total_latency_ms: float = 0

    attempts: list[SECResearchAttempt] = Field(
        default_factory=list
    )


class AdaptiveSECResponse(SECResearchResponse):

    model_config = ConfigDict(
        validate_assignment=True
    )

    adaptive_telemetry: AdaptiveSECTelemetry = Field(
        default_factory=AdaptiveSECTelemetry
    )
