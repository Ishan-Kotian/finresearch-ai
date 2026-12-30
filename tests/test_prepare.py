import pytest

from financial.fact_validation import validate_dataframe
from pipelines.prepare import flatten_company_facts


def test_flatten_company_facts():

    payload = {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 1000000,
                                "form": "10-K",
                                "fy": 2024,
                                "fp": "FY",
                                "filed": "2025-02-01",
                                "accn": "0000000000-25-000001",
                            }
                        ]
                    }
                }
            }
        }
    }

    df = flatten_company_facts(
        "TEST",
        "0000000000",
        payload,
    )

    assert len(df) == 1
    assert df.iloc[0]["metric"] == "net_income"
    assert df.iloc[0]["value"] == 1000000
    assert df.iloc[0]["ticker"] == "TEST"


def test_empty_financial_facts():

    df = flatten_company_facts(
        "TEST",
        "0000000000",
        {},
    )

    assert df.empty
    assert "metric" in df.columns


def test_unsupported_form():

    payload = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 500000,
                                "form": "8-K",
                            }
                        ]
                    }
                }
            }
        }
    }

    df = flatten_company_facts(
        "TEST",
        "0000000000",
        payload,
    )

    assert df.empty


def capital_spending(*rows):

    concepts = {}

    for concept, end, value in rows:

        concepts.setdefault(
            concept, {"units": {"USD": []}}
        )["units"]["USD"].append({
            "start": f"{end[:4]}-01-01",
            "end": end,
            "val": value,
            "form": "10-K",
            "filed": "2026-02-01",
            "accn": "0000000000-26-000001",
        })

    return flatten_company_facts(
        "TEST", "0000000000", {"facts": {"us-gaap": concepts}}
    )


def test_combined_capital_spending_tag_is_used():

    df = capital_spending(
        ("PaymentsToAcquireProductiveAssets", "2025-12-31", 6042)
    )

    assert df["metric"].tolist() == ["capital_expenditure"]
    assert df["value"].tolist() == [6042]


def test_preferred_capital_spending_tag_wins_for_its_period():

    plain = "PaymentsToAcquirePropertyPlantAndEquipment"
    combined = "PaymentsToAcquireProductiveAssets"

    df = capital_spending(
        (plain, "2025-12-31", 10),
        (combined, "2025-12-31", 12),
        (combined, "2024-12-31", 9),
    )

    assert sorted(df["value"]) == [9, 10]


def income_statement(**concepts):

    row = {
        "start": "2025-01-01",
        "end": "2025-12-31",
        "form": "10-K",
        "filed": "2026-02-05",
        "accn": "0000000000-26-000001",
    }

    facts = {
        concept: {"units": {"USD": [{**row, **changes}]}}
        for concept, changes in concepts.items()
    }

    df = flatten_company_facts(
        "TEST", "0000000000", {"facts": {"us-gaap": facts}}
    )

    return df[df["metric"] == "gross_profit"]


def test_gross_profit_is_calculated_when_none_is_filed():

    df = income_statement(
        Revenues={"val": 402836},
        # Leaves out hedging, so it must not be the one used.
        RevenueFromContractWithCustomerExcludingAssessedTax={"val": 402000},
        CostOfRevenue={"val": 162535},
    )

    assert df["value"].tolist() == [240301]
    assert df["xbrl_concept"].tolist() == ["RevenueLessCostOfRevenue"]

    valid, rejected = validate_dataframe(df)

    assert len(valid) == 1
    assert rejected.empty


def test_filed_gross_profit_wins():

    df = income_statement(
        Revenues={"val": 100}, CostOfRevenue={"val": 40}, GrossProfit={"val": 61}
    )

    assert df["value"].tolist() == [61]


@pytest.mark.parametrize(
    "difference",
    [
        {"accn": "0000000000-25-000001"},
        {"start": "2025-10-01"},
        {"end": "2025-09-30"},
    ],
)
def test_gross_profit_needs_the_same_filing_and_period(difference):

    df = income_statement(
        Revenues={"val": 100}, CostOfRevenue={"val": 40, **difference}
    )

    assert df.empty
