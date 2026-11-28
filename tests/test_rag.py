import pytest

from rag.chunker import (
    count_tokens,
    split_text,
    generate_chunk_id,
    chunk_document,
)

from rag.document_parser import (
    FinancialDocument,
    DocumentSection,
)


def test_chunk_token_limit():

    text = (
        "Revenue increased during the "
        "financial reporting period. "
    ) * 200

    chunks = split_text(
        text,
        chunk_size=100,
        overlap=20
    )

    assert len(chunks) > 1

    assert all(
        count_tokens(chunk) <= 100
        for chunk in chunks
    )


def test_empty_text_chunking():

    assert split_text("") == []

    assert split_text("   ") == []


def test_invalid_chunk_overlap():

    with pytest.raises(ValueError):

        split_text(
            "Financial report",
            chunk_size=100,
            overlap=100
        )


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        split_text(
            "Financial report",
            chunk_size=0
        )


def test_deterministic_chunk_id():

    first = generate_chunk_id(
        "document123",
        0,
        0,
        "Revenue increased"
    )

    second = generate_chunk_id(
        "document123",
        0,
        0,
        "Revenue increased"
    )

    assert first == second

    assert len(first) == 64


def test_different_chunk_ids():

    first = generate_chunk_id(
        "document123",
        0,
        0,
        "Revenue increased"
    )

    second = generate_chunk_id(
        "document123",
        0,
        1,
        "Revenue increased"
    )

    assert first != second


def test_unicode_chunking():

    text = (
        "Revenue €100 million — "
        "international operations increased. "
    ) * 100

    chunks = split_text(
        text,
        chunk_size=50,
        overlap=10
    )

    assert chunks

    assert all(
        "\ufffd" not in chunk
        for chunk in chunks
    )


def test_document_metadata_preservation():

    document = FinancialDocument(

        document_id="test_document",

        ticker="NVDA",

        cik="0001045810",

        form="10-K",

        filing_date="2025-02-26",

        report_date="2025-01-26",

        accession="test-accession",

        source_url="https://www.sec.gov/test",

        local_path="NVDA/test.html",

        sections=[

            DocumentSection(

                section_name="risk_factors",

                text=(
                    "Supply chain disruptions "
                    "may affect future operations. "
                ) * 100
            )
        ]
    )

    chunks = chunk_document(document)

    assert len(chunks) > 0

    for chunk in chunks:

        assert chunk.ticker == "NVDA"

        assert chunk.form == "10-K"

        assert chunk.document_id == "test_document"

        assert chunk.section_name == "risk_factors"

        assert chunk.source_url == document.source_url

        assert chunk.token_count > 0


def test_section_boundary_preservation():

    document = FinancialDocument(

        document_id="test_document",

        ticker="NVDA",

        cik="0001045810",

        form="10-K",

        filing_date="2025-02-26",

        accession="test-accession",

        source_url="https://www.sec.gov/test",

        local_path="NVDA/test.html",

        sections=[

            DocumentSection(

                section_name="risk_factors",

                text="Supply chain risk. " * 100
            ),

            DocumentSection(

                section_name="business_overview",

                text="Artificial intelligence products. " * 100
            )
        ]
    )

    chunks = chunk_document(document)

    assert {
        chunk.section_name for chunk in chunks
    } == {
        "risk_factors",
        "business_overview"
    }

    for chunk in chunks:

        if chunk.section_name == "risk_factors":

            assert "Artificial intelligence" not in chunk.text

        else:

            assert "Supply chain risk" not in chunk.text