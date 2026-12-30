import xml.etree.ElementTree as ElementTree
from datetime import date

import pandas as pd
import pytest

from agents.schemas import AgentName
from agents.supervisor_charts import (
    Bar,
    BarPanel,
    Chart,
    growth_chart,
    margin_chart,
    price_chart,
    render_svg,
    spread,
)
from agents.supervisor_schemas import Finding


YEAR_END = date(2025, 12, 31)


def figure(ticker, row, value, agent=AgentName.FINANCIAL, end=YEAR_END):
    return Finding(
        agent=agent, ticker=ticker, statement="x", row=row,
        value=value, period_end=end, cell="x",
    )


def test_companies_are_compared_within_each_margin():
    chart = margin_chart(
        [
            figure("AMD", "gross_margin", "0.495"),
            figure("NVDA", "gross_margin", "0.711"),
            figure("AMD", "operating_margin", "0.107"),
        ]
    )
    assert [panel.title for panel in chart.panels] == [
        "Gross margin", "Operating margin",
    ]
    assert [bar.label for bar in chart.panels[0].bars] == ["AMD", "NVDA"]
    # A missing figure is left out, not drawn as zero.
    assert [bar.label for bar in chart.panels[1].bars] == ["AMD"]


def test_one_company_gets_one_panel():
    chart = margin_chart(
        [
            figure("AMD", "gross_margin", "0.495"),
            figure("AMD", "operating_margin", "0.107"),
        ]
    )
    assert chart.title == "AMD margins"
    assert len(chart.panels) == 1


def test_no_chart_for_a_single_number():
    assert margin_chart([figure("AMD", "gross_margin", "0.5")]) is None
    assert growth_chart([figure("AMD", "revenue_growth", "0.3")]) is None
    assert price_chart(None) is None


def test_risk_ratings_are_not_charted_as_margins():
    risk = [
        figure(ticker, "operating_margin", "0.1", AgentName.RISK, None)
        for ticker in ("AMD", "NVDA")
    ]
    assert margin_chart(risk) is None


def test_latest_year_wins():
    older = figure("AMD", "revenue_growth", "0.1", end=date(2024, 12, 31))
    chart = growth_chart(
        [
            figure("AMD", "revenue_growth", "0.3"),
            older,
            figure("NVDA", "revenue_growth", "0.6"),
        ]
    )
    assert chart.panels[0].bars[0].value == 0.3


def test_prices_start_at_100():
    prices = pd.DataFrame(
        {"AMD": [50.0, 75.0], "NVDA": [200.0, 100.0]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    chart = price_chart(prices)
    assert [line.values for line in chart.lines] == [[100, 150], [100, 50]]
    svg = render_svg(chart)
    assert "AMD 150" in svg and "NVDA 50" in svg


@pytest.mark.parametrize("values", [[0.4, 0.1], [0.4, -0.2], [0.0, 0.0]])
def test_bars_are_valid_svg_and_labeled(values):
    chart = Chart(
        name="x", title="A < B", subtitle="s",
        panels=[
            BarPanel(
                bars=[Bar(label=f"C{i}", value=v) for i, v in enumerate(values)]
            )
        ],
    )
    svg = render_svg(chart)
    ElementTree.fromstring(svg)
    for value in values:
        assert f">{value:.1%}<" in svg


def test_labels_never_overlap():
    placed = spread([100, 101, 102, 250], gap=18, lowest=255)
    ordered = sorted(placed)
    assert all(b - a >= 18 for a, b in zip(ordered, ordered[1:]))
    assert max(placed) <= 255
