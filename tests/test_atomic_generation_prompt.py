from prompts.financial_rag import SYSTEM_PROMPT


def test_atomic_generation_section():
    assert "ATOMIC CLAIM GENERATION" in SYSTEM_PROMPT


def test_maximum_claim_instruction():
    assert "at most four factual claims" in SYSTEM_PROMPT


def test_claim_length_instruction():
    assert "35 words" in SYSTEM_PROMPT


def test_single_assertion_instruction():
    assert "verifiable assertion" in SYSTEM_PROMPT


def test_separate_financial_drivers():
    assert "Separate reported financial figures" in SYSTEM_PROMPT


def test_direct_evidence_instruction():
    assert "one directly supporting evidence" in SYSTEM_PROMPT


def test_duplicate_claim_prevention():
    assert "Do not repeat the same factual assertion" in SYSTEM_PROMPT


def test_empty_claim_handling():
    assert "insufficient_evidence to true" in SYSTEM_PROMPT


def test_concise_answer_instruction():
    assert "one concise sentence" in SYSTEM_PROMPT


def test_conservative_generation():
    assert "Prefer fewer well-supported claims" in SYSTEM_PROMPT
