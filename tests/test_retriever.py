
from datetime import date

import pandas as pd
import pytest

from rag.retriever import (
    RetrievalFilters,
    apply_metadata_filters,
    deduplicate_results,
)


@pytest.fixture
def sample_metadata():

    return pd.DataFrame({

        "ticker": [
            "NVDA",
            "AAPL",
            "MSFT",
            "NVDA"
        ],

        "form": [
            "10-K",
            "10-Q",
            "10-K",
            "10-Q"
        ],

        "section_name": [
            "risk_factors",
            "financial_statements",
            "management_discussion",
            "risk_factors"
        ],

        "filing_date": [
            "2025-02-20",
            "2025-05-01",
            "2025-07-30",
            "2026-05-20"
        ],

        "document_id": [
            "doc1",
            "doc2",
            "doc3",
            "doc4"
        ],

        "text": [
            "GPU supply chain risks",
            "iPhone revenue growth",
            "Cloud infrastructure",
            "GPU supply chain risks"
        ],
    })


def test_ticker_filter(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            tickers=["nvda"]
        )
    )

    assert len(results) == 2

    assert set(results["ticker"]) == {"NVDA"}


def test_multiple_tickers(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            tickers=["AAPL", "MSFT"]
        )
    )

    assert len(results) == 2


def test_form_filter(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            forms=["10-K"]
        )
    )

    assert len(results) == 2

    assert set(results["form"]) == {"10-K"}


def test_section_filter(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            sections=["risk_factors"]
        )
    )

    assert len(results) == 2


def test_date_filter(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(

            start_date=date(2025, 1, 1),

            end_date=date(2025, 12, 31)
        )
    )

    assert len(results) == 3


def test_combined_filters(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(

            tickers=["NVDA"],

            forms=["10-K"],

            sections=["risk_factors"]
        )
    )

    assert len(results) == 1


def test_no_matching_company(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            tickers=["UNKNOWN"]
        )
    )

    assert results.empty


def test_invalid_date_range(sample_metadata):

    with pytest.raises(ValueError):

        apply_metadata_filters(

            sample_metadata,

            RetrievalFilters(

                start_date=date(2026, 1, 1),

                end_date=date(2025, 1, 1)
            )
        )


def test_no_filters(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters()
    )

    assert len(results) == len(sample_metadata)


def test_duplicate_evidence_removed():

    data = pd.DataFrame({

        "document_id": [
            "doc1",
            "doc1"
        ],

        "text": [
            "GPU supply risks",
            "GPU   supply risks"
        ]
    })

    results = deduplicate_results(data)

    assert len(results) == 1


def test_different_filings_preserved(
    sample_metadata
):

    results = deduplicate_results(
        sample_metadata
    )

    assert len(results) == 4


def test_empty_ticker_filter(sample_metadata):

    results = apply_metadata_filters(

        sample_metadata,

        RetrievalFilters(
            tickers=[]
        )
    )

    assert results.empty
