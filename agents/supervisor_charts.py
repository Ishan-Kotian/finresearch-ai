"""Charts for a research report, drawn as SVG from checked figures.

Chart data comes from findings the critic accepted and from the stored
price history. No model is involved. The same SVG is used on the web page,
in the HTML report and next to the Markdown report.
"""

from datetime import date
from html import escape

from pydantic import BaseModel, Field, FiniteFloat

from agents.schemas import AgentName


SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# Colorblind-checked in this order, so companies take them in order.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

WIDTH = 720
MARGINS = (
    ("gross_margin", "Gross margin"),
    ("operating_margin", "Operating margin"),
    ("net_profit_margin", "Net profit margin"),
)
COMPANY_FIGURES = {AgentName.FINANCIAL, AgentName.COMPETITOR}


class Bar(BaseModel):
    label: str
    value: FiniteFloat


class BarPanel(BaseModel):
    title: str = ""
    bars: list[Bar] = Field(min_length=1)


class Line(BaseModel):
    label: str
    values: list[FiniteFloat] = Field(min_length=2)


class Chart(BaseModel):
    name: str
    title: str
    subtitle: str
    # A chart has bar panels, or dates with one line per company.
    panels: list[BarPanel] = Field(default_factory=list)
    dates: list[date] = Field(default_factory=list)
    lines: list[Line] = Field(default_factory=list)


# Choosing what to draw


def latest_figures(findings, row):
    """{ticker: finding} for one measure, using each latest fiscal year."""
    figures = {}
    for item in findings:
        if (
            item.row != row
            or item.agent not in COMPANY_FIGURES
            or item.value is None
        ):
            continue
        current = figures.get(item.ticker)
        if current is None or item.period_end > current.period_end:
            figures[item.ticker] = item
    return figures


def describe_years(figures):
    return "Fiscal years ended " + ", ".join(
        f"{ticker} {item.period_end}" for ticker, item in figures.items()
    )


def margin_chart(findings):
    measures = [
        (label, latest_figures(findings, row)) for row, label in MARGINS
    ]
    measures = [(label, figures) for label, figures in measures if figures]
    if not measures:
        return None
    shown = measures[0][1]
    companies = {ticker for _, figures in measures for ticker in figures}

    if len(companies) == 1:
        if len(measures) < 2:
            return None
        ticker = next(iter(companies))
        panels = [
            BarPanel(
                bars=[
                    Bar(label=label, value=float(figures[ticker].value))
                    for label, figures in measures
                ]
            )
        ]
        title = f"{ticker} margins"
    else:
        panels = [
            BarPanel(
                title=label,
                bars=[
                    Bar(label=ticker, value=float(item.value))
                    for ticker, item in figures.items()
                ],
            )
            for label, figures in measures
        ]
        title = "Margins"
    return Chart(
        name="margins",
        title=title,
        subtitle=f"Share of revenue. {describe_years(shown)}",
        panels=panels,
    )


def growth_chart(findings):
    figures = latest_figures(findings, "revenue_growth")
    if len(figures) < 2:
        return None
    return Chart(
        name="revenue_growth",
        title="Revenue growth",
        subtitle=(
            f"Change from the previous fiscal year. {describe_years(figures)}"
        ),
        panels=[
            BarPanel(
                bars=[
                    Bar(label=ticker, value=float(item.value))
                    for ticker, item in figures.items()
                ]
            )
        ],
    )


def price_chart(prices):
    """`prices` has one column per company, indexed by date."""
    if prices is None or len(prices) < 2:
        return None
    indexed = prices / prices.iloc[0] * 100
    first, last = indexed.index[0].date(), indexed.index[-1].date()
    return Chart(
        name="share_prices",
        title="Share price, starting at 100",
        subtitle=f"Adjusted daily close, {first} to {last}. Local dataset",
        dates=[item.date() for item in indexed.index],
        lines=[
            Line(
                label=ticker,
                values=[round(float(value), 2) for value in indexed[ticker]],
            )
            for ticker in indexed.columns
        ],
    )


def build_charts(findings, evidence, tickers, plan, coverage, as_of):
    charts = [margin_chart(findings), growth_chart(findings)]
    # Draw prices only when a specialist used them.
    if plan.market_period and any(
        item.source_type == "market_prices" for item in evidence
    ):
        charts.append(
            price_chart(
                coverage.price_history(
                    tickers,
                    plan.market_period.start,
                    min(plan.market_period.end, as_of),
                )
            )
        )
    return [chart for chart in charts if chart is not None]


# Drawing


def number(value):
    return f"{value:.1f}".rstrip("0").rstrip(".")


def text(x, y, content, size=13, color=TEXT, anchor="start", weight=400):
    return (
        f'<text x="{number(x)}" y="{number(y)}" font-size="{size}" '
        f'fill="{color}" text-anchor="{anchor}" font-weight="{weight}">'
        f"{escape(content)}</text>"
    )


def rule(x1, y1, x2, y2, color=GRID):
    return (
        f'<line x1="{number(x1)}" y1="{number(y1)}" x2="{number(x2)}" '
        f'y2="{number(y2)}" stroke="{color}" stroke-width="1"/>'
    )


def bar_path(zero, end, y, height):
    """A bar with rounded corners at the data end only."""
    radius = min(4, abs(end - zero))
    inner = end - radius if end >= zero else end + radius
    return (
        f"M{number(zero)} {number(y)}H{number(inner)}"
        f"Q{number(end)} {number(y)} {number(end)} {number(y + radius)}"
        f"V{number(y + height - radius)}"
        f"Q{number(end)} {number(y + height)} "
        f"{number(inner)} {number(y + height)}H{number(zero)}Z"
    )


def draw_bars(chart, top):
    """Horizontal bars on one shared scale. Every bar is labeled."""
    left, right = 150, WIDTH - 70
    values = [bar.value for panel in chart.panels for bar in panel.bars]
    low, high = min(0, *values), max(0, *values)
    span = (high - low) or 1
    if low < 0:
        left += 60

    def scale(value):
        return left + (value - low) / span * (right - left)

    zero = scale(0)
    parts = []
    y = top
    for panel in chart.panels:
        if panel.title:
            parts.append(text(24, y + 12, panel.title, weight=600))
            y += 24
        start = y
        for bar in panel.bars:
            end = scale(bar.value)
            shown = f"{bar.value:.1%}"
            parts.append(text(24, y + 14, bar.label, color=MUTED))
            parts.append(
                f'<path d="{bar_path(zero, end, y, 18)}" fill="{SERIES[0]}">'
                f"<title>{escape(f'{bar.label}: {shown}')}</title></path>"
            )
            negative = bar.value < 0
            parts.append(
                text(
                    end + (-6 if negative else 6),
                    y + 14,
                    shown,
                    anchor="end" if negative else "start",
                )
            )
            y += 26
        parts.append(rule(zero, start - 4, zero, y - 4, MUTED))
        y += 14
    return parts, y


def nice_step(span):
    for step in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if span / step <= 5:
            return step
    return 2500


def spread(positions, gap, lowest):
    """Move label positions apart so none overlap, keeping their order."""
    order = sorted(range(len(positions)), key=positions.__getitem__)
    placed = list(positions)
    previous = None
    for index in order:
        if previous is not None:
            placed[index] = max(placed[index], previous + gap)
        previous = placed[index]
    limit = lowest
    for index in reversed(order):
        placed[index] = min(placed[index], limit)
        limit = placed[index] - gap
    return placed


def draw_lines(chart, top):
    left, right, height = 60, WIDTH - 110, 260
    bottom = top + height
    values = [value for line in chart.lines for value in line.values]
    step = nice_step(max(values) - min(values))
    low = int(min(values) // step) * step
    high = -int(-max(values) // step) * step
    if high == low:
        high += step

    first = chart.dates[0].toordinal()
    days = (chart.dates[-1].toordinal() - first) or 1

    def across(day):
        return left + (day.toordinal() - first) / days * (right - left)

    def up(value):
        return bottom - (value - low) / (high - low) * height

    parts = []
    for tick in range(low, high + 1, step):
        # The starting level is the line to compare against.
        color = MUTED if tick == 100 else GRID
        parts.append(rule(left, up(tick), right, up(tick), color))
        parts.append(
            text(left - 8, up(tick) + 4, f"{tick:,}", 12, MUTED, "end")
        )

    count = min(5, len(chart.dates))
    for index in range(count):
        day = chart.dates[
            round(index * (len(chart.dates) - 1) / max(1, count - 1))
        ]
        anchor = (
            "start" if index == 0 else "end" if index == count - 1 else "middle"
        )
        parts.append(
            text(across(day), bottom + 20, f"{day:%b %Y}", 12, MUTED, anchor)
        )

    ends = [up(line.values[-1]) for line in chart.lines]
    labels = spread(ends, 18, bottom)
    for color, line, end, label in zip(SERIES, chart.lines, ends, labels):
        points = " ".join(
            f"{number(across(day))},{number(up(value))}"
            for day, value in zip(chart.dates, line.values)
        )
        final = f"{line.label} {line.values[-1]:.0f}"
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" '
            f'stroke-linecap="round"><title>{escape(final)}</title></polyline>'
        )
        parts.append(
            f'<circle cx="{number(right)}" cy="{number(end)}" r="4" '
            f'fill="{color}" stroke="{SURFACE}" stroke-width="2"/>'
        )
        if abs(label - end) > 1:
            parts.append(rule(right + 6, end, right + 16, label, MUTED))
        parts.append(text(right + 20, label + 4, final))
    return parts, bottom + 34


def draw_legend(chart, y):
    parts, x = [], 24
    for color, line in zip(SERIES, chart.lines):
        parts.append(
            f'<rect x="{x}" y="{y - 8}" width="14" height="4" rx="2" '
            f'fill="{color}"/>'
        )
        parts.append(text(x + 20, y - 2, line.label, 12, MUTED))
        x += 40 + 8 * len(line.label)
    return parts


def describe(chart):
    """The chart in words, for screen readers."""
    if chart.lines:
        return "; ".join(
            f"{line.label} ended at {line.values[-1]:.0f}"
            for line in chart.lines
        )
    return "; ".join(
        (f"{panel.title}: " if panel.title else "")
        + ", ".join(f"{bar.label} {bar.value:.1%}" for bar in panel.bars)
        for panel in chart.panels
    )


def render_svg(chart):
    parts = [text(24, 30, chart.title, 17, weight=600)]
    y = 50
    # Wrap the subtitle: five companies' year ends don't fit on one line.
    words, row = chart.subtitle.split(), ""
    for word in words:
        if len(row) + len(word) > 100:
            parts.append(text(24, y, row, 12, MUTED))
            row, y = "", y + 16
        row = f"{row} {word}".strip()
    parts.append(text(24, y, row, 12, MUTED))
    y += 24

    if chart.lines:
        if len(chart.lines) > 1:
            parts += draw_legend(chart, y + 4)
            y += 20
        body, y = draw_lines(chart, y + 8)
    else:
        body, y = draw_bars(chart, y)
    height = round(y + 6)
    label = escape(f"{chart.title}. {describe(chart)}", quote=True)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" '
        f'height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" '
        f'aria-label="{label}" font-family="{FONT}">'
        f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>'
        + "".join(parts + body)
        + "</svg>"
    )
