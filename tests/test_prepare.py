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
