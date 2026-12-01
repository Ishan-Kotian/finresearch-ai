import pytest

from research.schemas import ResearchIntent

from prompts.financial_rag import (
    SYSTEM_PROMPT,
    PROMPT_VERSION,
    INTENT_INSTRUCTIONS,
    get_intent_instruction,
    build_system_prompt,
)


def test_prompt_version():

    assert PROMPT_VERSION == "1.0.0"


def test_system_prompt_exists():

    assert len(SYSTEM_PROMPT) > 100


def test_evidence_only_instruction():

    assert "only the supplied" in SYSTEM_PROMPT


def test_untrusted_evidence_instruction():

    assert "untrusted data" in SYSTEM_PROMPT


def test_no_invented_facts():

    assert "Do not invent" in SYSTEM_PROMPT


def test_citation_instruction():

    assert "evidence IDs" in SYSTEM_PROMPT


def test_insufficient_evidence_instruction():

    assert "insufficient_evidence" in SYSTEM_PROMPT


def test_financial_units_instruction():

    assert "currencies, units" in SYSTEM_PROMPT


def test_json_output_instruction():

    assert "JSON object" in SYSTEM_PROMPT


def test_all_intents_supported():

    assert set(INTENT_INSTRUCTIONS) == set(
        ResearchIntent
    )


@pytest.mark.parametrize(
    "intent",
    list(ResearchIntent),
)
def test_intent_instruction(intent):

    instruction = get_intent_instruction(
        intent
    )

    assert isinstance(instruction, str)

    assert instruction.strip()


def test_primary_intent_prompt():

    prompt = build_system_prompt(
        ResearchIntent.REVENUE_ANALYSIS
    )

    assert SYSTEM_PROMPT in prompt

    assert get_intent_instruction(
        ResearchIntent.REVENUE_ANALYSIS
    ) in prompt


def test_secondary_intent_prompt():

    prompt = build_system_prompt(
        ResearchIntent.COMPANY_COMPARISON,
        [
            ResearchIntent.REVENUE_ANALYSIS,
            ResearchIntent.PROFITABILITY,
        ],
    )

    assert get_intent_instruction(
        ResearchIntent.REVENUE_ANALYSIS
    ) in prompt

    assert get_intent_instruction(
        ResearchIntent.PROFITABILITY
    ) in prompt


def test_duplicate_intent_removed():

    intent = ResearchIntent.REVENUE_ANALYSIS

    prompt = build_system_prompt(
        intent,
        [intent, intent],
    )

    assert prompt.count(
        get_intent_instruction(intent)
    ) == 1


def test_deterministic_prompt():

    first = build_system_prompt(
        ResearchIntent.RISK_ANALYSIS
    )

    second = build_system_prompt(
        ResearchIntent.RISK_ANALYSIS
    )

    assert first == second
