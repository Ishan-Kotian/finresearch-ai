import hashlib
import json
import time

from pydantic import BaseModel, Field

from config.settings import (
    RESEARCH_CONTEXT_WINDOW,
    RESEARCH_MAX_OUTPUT_TOKENS,
    RESEARCH_CONTEXT_SAFETY_MARGIN,
)

from llm.schemas import LLMMessage

from research.schemas import (
    GeneratedResearchAnswer,
)

from research.query_understanding import (
    QueryUnderstandingResult,
)

from research.context_builder import (
    FinancialContext,
    validate_context_integrity,
)

from research.token_budget import (
    FinancialTokenCounter,
    validate_prompt_capacity,
)

from prompts.financial_rag import (
    PROMPT_VERSION,
    build_system_prompt,
)


class FinancialPrompt(BaseModel):

    messages: list[LLMMessage]

    response_schema: dict

    evidence_ids: list[str]

    prompt_version: str

    prompt_sha256: str

    context_sha256: str

    prompt_tokens: int = Field(ge=0)

    schema_tokens: int = Field(ge=0)

    estimated_input_tokens: int = Field(ge=0)

    reserved_output_tokens: int = Field(gt=0)

    safety_margin_tokens: int = Field(ge=0)

    remaining_context_tokens: int = Field(ge=0)

    latency_ms: float = Field(ge=0)

    warnings: list[str] = Field(
        default_factory=list
    )


def canonical_json(value) -> str:

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def calculate_prompt_hash(
    messages: list[LLMMessage],
    response_schema: dict,
) -> str:

    payload = {
        "messages": [
            message.model_dump()
            for message in messages
        ],
        "response_schema": response_schema,
        "prompt_version": PROMPT_VERSION,
    }

    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def validate_plan_context(
    plan: QueryUnderstandingResult,
    context: FinancialContext,
) -> None:

    if plan.requires_clarification:

        raise ValueError(
            "Query requires clarification"
        )

    if plan.original_question != context.question:

        raise ValueError(
            "Question mismatch between "
            "query plan and context"
        )

    if plan.tickers != context.tickers:

        raise ValueError(
            "Company mismatch between "
            "query plan and context"
        )

    validate_context_integrity(context)


def build_user_payload(
    plan: QueryUnderstandingResult,
    context: FinancialContext,
) -> dict:

    evidence = (
        json.loads(context.serialized_context)
        if context.serialized_context
        else []
    )

    return {
        "research_question": (
            plan.original_question
        ),

        "requested_companies": plan.tickers,

        "research_intent": plan.intent.value,

        "financial_topics": plan.topics,

        "requested_period": (
            plan.temporal.model_dump(
                mode="json"
            )
        ),

        "available_evidence": evidence,

        "missing_companies": (
            context.missing_companies
        ),

        "context_insufficient": (
            context.insufficient_context
        ),

        "retrieval_limitations": (
            context.warnings
        ),

        "task": (
            "Answer the research question using "
            "only available evidence. Follow "
            "the system instructions and cite "
            "each material factual claim."
        ),
    }


class FinancialPromptBuilder:

    def __init__(
        self,
        token_counter=None,
    ):

        self.token_counter = (
            token_counter
            if token_counter is not None
            else FinancialTokenCounter()
        )

    def build(
        self,
        plan: QueryUnderstandingResult,
        context: FinancialContext,
    ) -> FinancialPrompt:

        start = time.perf_counter()

        validate_plan_context(
            plan,
            context,
        )

        system_prompt = build_system_prompt(
            intent=plan.intent,
            secondary_intents=(
                plan.secondary_intents
            ),
        )

        user_payload = build_user_payload(
            plan,
            context,
        )

        messages = [
            LLMMessage(
                role="system",
                content=system_prompt,
            ),

            LLMMessage(
                role="user",
                content=canonical_json(
                    user_payload
                ),
            ),
        ]

        response_schema = (
            GeneratedResearchAnswer
            .model_json_schema()
        )

        prompt_tokens = (
            self.token_counter.count_messages([
                message.model_dump()
                for message in messages
            ])
        )

        schema_tokens = (
            self.token_counter.count_tokens(
                canonical_json(
                    response_schema
                )
            )
        )

        # Conservative reservation for structured
        # output overhead. Ollama may implement
        # the schema as a grammar rather than
        # literal prompt tokens.
        estimated_input_tokens = (
            prompt_tokens + schema_tokens
        )

        remaining = validate_prompt_capacity(
            prompt_tokens=estimated_input_tokens,
            context_window=RESEARCH_CONTEXT_WINDOW,
            output_tokens=RESEARCH_MAX_OUTPUT_TOKENS,
            safety_margin=(
                RESEARCH_CONTEXT_SAFETY_MARGIN
            ),
        )

        evidence_ids = [
            item.evidence.evidence_id
            for item in context.selected_evidence
        ]

        return FinancialPrompt(
            messages=messages,
            response_schema=response_schema,
            evidence_ids=evidence_ids,
            prompt_version=PROMPT_VERSION,
            prompt_sha256=calculate_prompt_hash(
                messages,
                response_schema,
            ),
            context_sha256=context.context_sha256,
            prompt_tokens=prompt_tokens,
            schema_tokens=schema_tokens,
            estimated_input_tokens=(
                estimated_input_tokens
            ),
            reserved_output_tokens=(
                RESEARCH_MAX_OUTPUT_TOKENS
            ),
            safety_margin_tokens=(
                RESEARCH_CONTEXT_SAFETY_MARGIN
            ),
            remaining_context_tokens=remaining,
            latency_ms=(
                time.perf_counter() - start
            ) * 1000,
            warnings=list(context.warnings),
        )


def validate_prompt_integrity(
    prompt: FinancialPrompt,
) -> bool:

    expected_hash = calculate_prompt_hash(
        prompt.messages,
        prompt.response_schema,
    )

    if expected_hash != prompt.prompt_sha256:

        raise ValueError(
            "Prompt checksum mismatch"
        )

    if prompt.prompt_version != PROMPT_VERSION:

        raise ValueError(
            "Unexpected prompt version"
        )

    if len(prompt.messages) != 2:

        raise ValueError(
            "Unexpected message count"
        )

    if [
        message.role
        for message in prompt.messages
    ] != ["system", "user"]:

        raise ValueError(
            "Unexpected message roles"
        )

    if prompt.response_schema != (
        GeneratedResearchAnswer
        .model_json_schema()
    ):

        raise ValueError(
            "Unexpected response schema"
        )

    payload = json.loads(
        prompt.messages[1].content
    )

    evidence_ids = [
        item["evidence_id"]
        for item in payload["available_evidence"]
    ]

    if evidence_ids != prompt.evidence_ids:

        raise ValueError(
            "Prompt evidence registry mismatch"
        )

    if len(evidence_ids) != len(set(evidence_ids)):

        raise ValueError(
            "Duplicate prompt evidence IDs"
        )

    return True
