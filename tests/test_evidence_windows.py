import pytest

from verification.evidence_windows import (
    sentence_spans,
    FinancialEvidenceWindowExtractor,
)


TEXT = (
    "Revenue was $30 billion. "
    "Operating income was $18 billion. "
    "Gross margin was 60%. "
    "Demand increased. "
    "Supply constraints remained."
)


def test_sentence_count():

    assert len(sentence_spans(TEXT)) == 5


def test_overlapping_windows():

    extractor = FinancialEvidenceWindowExtractor(
        window_size=3,
        stride=1,
    )

    windows = extractor.extract(TEXT, "E001")

    assert len(windows) == 3

    assert windows[0].sentence_count == 3

    assert windows[1].sentence_count == 3


def test_original_text_preserved():

    extractor = FinancialEvidenceWindowExtractor()

    for window in extractor.extract(TEXT, "E001"):

        assert window.text == TEXT[
            window.start:window.end
        ]


def test_evidence_identifier():

    extractor = FinancialEvidenceWindowExtractor()

    windows = extractor.extract(TEXT, "E001")

    assert all(
        window.evidence_id == "E001"
        for window in windows
    )


def test_unique_window_ids():

    extractor = FinancialEvidenceWindowExtractor()

    windows = extractor.extract(TEXT, "E001")

    ids = [window.window_id for window in windows]

    assert len(ids) == len(set(ids))


def test_decimal_preservation():

    text = "Revenue was $25.8 billion. Demand increased."

    assert len(sentence_spans(text)) == 2


def test_company_abbreviation():

    text = "Apple Inc. reported revenue. Demand increased."

    assert len(sentence_spans(text)) == 2


def test_single_sentence():

    extractor = FinancialEvidenceWindowExtractor()

    windows = extractor.extract(
        "Revenue increased.",
        "E001",
    )

    assert len(windows) == 1


def test_empty_text():

    extractor = FinancialEvidenceWindowExtractor()

    assert extractor.extract("", "E001") == []


@pytest.mark.parametrize(
    "window_size,stride",
    [(0, 1), (3, 0), (2, 3)],
)
def test_invalid_configuration(window_size, stride):

    with pytest.raises(ValueError):

        FinancialEvidenceWindowExtractor(
            window_size=window_size,
            stride=stride,
        )


def test_invalid_input():

    extractor = FinancialEvidenceWindowExtractor()

    with pytest.raises(TypeError):

        extractor.extract(None, "E001")
