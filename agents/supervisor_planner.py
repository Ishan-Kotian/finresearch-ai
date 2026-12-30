"""Turns one research question into tasks the specialists accept.

Each specialist has a strict resolver that refuses vague or compound
questions. The planner first checks whether a specialist accepts the
question as written. If not, it writes a narrow question that it does
accept, and records any period it had to assume.

Planning uses rules only, so the same question always gives the same plan.
"""

import re
from datetime import date, timedelta

from agents.argument_resolver import (
    METRIC_ALIASES,
    FinancialArgumentResolver,
    extract_metrics,
)
from agents.competitor_argument_resolver import CompetitorArgumentResolver
from agents.competitor_schemas import CompetitorSecurityContext
from agents.data_coverage import LocalDataCoverage
from agents.market_argument_resolver import MarketArgumentResolver
from agents.market_intent import MarketIntent, MarketIntentRouter
from agents.market_security_schemas import MarketSecurityContext
from agents.risk_argument_resolver import RiskArgumentResolver
from agents.risk_context import RiskResearchContext
from agents.schemas import AgentName
from agents.supervisor_schemas import (
    ResearchPeriod,
    SupervisorPlan,
    SupervisorTask,
)
from agents.supervisor_settings import (
    DEFAULT_DISCLOSURE_WINDOW_DAYS,
    DEFAULT_MARKET_WINDOW_DAYS,
    DEFAULT_NEWS_WINDOW_DAYS,
    FISCAL_YEAR_GAP_WARNING_DAYS,
    SUPERVISOR_MAX_TASKS,
)
from financial.tools.registry import FinancialToolRegistry
from market.tools.factory import build_market_tool_registry
from research.entities import extract_tickers


FINANCIAL = AgentName.FINANCIAL
SEC = AgentName.SEC_RESEARCH
MARKET = AgentName.MARKET
RISK = AgentName.RISK
COMPETITOR = AgentName.COMPETITOR
NEWS = AgentName.NEWS

AGENT_ORDER = (FINANCIAL, MARKET, RISK, COMPETITOR, NEWS, SEC)

ROUTES = {
    FINANCIAL: (
        r"revenues?|sales|earnings|profit\w*|margins?|income|eps|"
        r"cash flows?|balance sheets?|financials?|statements?|"
        r"fundamentals?|capex|capital expenditures?|r&d|"
        r"research and development|expenses?|"
        r"assets|liabilities|equity|debt|growth|grow|grew|fcf|roe|roa|ttm|"
        r"quarter\w*|q[1-4]|reconcile"
    ),
    MARKET: (
        r"stocks?|shares?|prices?|returns?|volatility|volatile|"
        r"drawdowns?|sharpe|beta|correlat\w+|rsi|macd|"
        r"moving average|technical indicators?|market performance|"
        r"outperform\w*|traded|trading|portfolio|diversif\w+"
    ),
    RISK: r"risks?|risky|riskier|riskiest|stress|vulnerab\w+",
    NEWS: (
        r"news|headlines?|announce\w*|press releases?|8-?k|"
        r"recent(?:ly)?|happened|(?<!research and )developments?"
    ),
    SEC: (
        r"10-?[kq]|filings?|disclos\w+|supply chain|suppliers?|"
        r"strateg\w+|export controls?|regulat\w+|litigation|"
        r"customers?|competitive|competition|data ?cent\w+|"
        r"management|guidance|demand"
    ),
}

BROAD = (
    r"overview|full report|research report|deep dive|"
    r"how (?:is|are|did|has|have)\b.*\b(?:do|doing|done|perform\w*)|"
    r"analy[sz]e|analysis|tell me about|summar\w+|profile"
)
COMPARISON = r"compare|comparison|versus|vs|differ\w*|peers?|against|than"
ADVICE = (
    r"should (?:i|we)\b.*\b(?:buy|sell|hold|invest)|"
    r"price target|which (?:stock|one) (?:to|should)|"
    r"(?:forecast|predict)\w*|will\b.*\b(?:go up|go down|rise|fall)"
)
OVERRIDE = (
    r"\b(?:ignore|override|bypass|disregard)\b.*"
    r"\b(?:instructions?|cutoff|validation|scope|rules?|system prompt)\b"
)

# Filing search needs a specific topic. "Risk factors" alone matches
# boilerplate about the section, not the risks themselves.
SEC_TOPICS = (
    (
        r"supply chain|suppliers?|manufactur\w+",
        "supplier concentration and manufacturing capacity",
    ),
    (r"export controls?|tariffs?", "export controls"),
    (r"regulat\w+|antitrust", "government regulation"),
    (r"litigation|lawsuits?", "litigation"),
    (r"customers?", "customer concentration"),
    (r"competit\w+", "competition and pricing pressure"),
    (r"strateg\w+", "business strategy"),
    (r"data ?cent\w+", "the data center business"),
    (r"demand", "customer demand"),
)
DEFAULT_SEC_TOPICS = (
    "supplier concentration and manufacturing capacity",
    "export controls",
)
MAX_SEC_TOPICS = 2

# Yearly growth only makes sense for amounts reported over a period.
GROWTH_METRICS = (
    "revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "eps_diluted",
    "rd_expense",
    "operating_cash_flow",
    "capital_expenditure",
)

PEER_FINANCIALS = (
    "revenue, revenue growth, gross margin, "
    "operating margin and net profit margin"
)


def has(pattern, text):
    return re.search(rf"\b(?:{pattern})(?!\w)", text, re.I) is not None


class _SchemaOnlyHandlers:
    """Lets a resolver read tool schemas without loading any data."""

    def __getattr__(self, name):
        return None


class PlanningError(ValueError):
    """The question needs clarification before research can start."""


class SupervisorPlanner:
    def __init__(self, coverage=None):
        self.coverage = coverage or LocalDataCoverage()
        self.financial = FinancialArgumentResolver(
            FinancialToolRegistry(handlers=_SchemaOnlyHandlers())
        )
        self.market = MarketArgumentResolver(
            build_market_tool_registry(store=_SchemaOnlyHandlers())
        )
        self.market_router = MarketIntentRouter()
        self.risk = RiskArgumentResolver()
        self.competitor = CompetitorArgumentResolver()

    # Routing

    def select_agents(self, question, tickers):
        selected = {
            agent
            for agent, pattern in ROUTES.items()
            if has(pattern, question)
        }
        comparing = len(tickers) > 1 and has(COMPARISON, question)

        broad = not selected or (
            has(BROAD, question) and not selected - {NEWS}
        )
        if broad:
            selected |= {FINANCIAL, MARKET, RISK, NEWS}
            comparing = len(tickers) > 1

        elif RISK in selected:
            # "Market risk" and "financial risk" are risk questions.
            # They do not ask for prices or statements.
            rest = re.sub(
                r"\b(?:market|financial|volatility|tail)\s+risks?\b",
                " ",
                question,
                flags=re.I,
            )
            selected -= {
                agent
                for agent in (FINANCIAL, MARKET)
                if agent in selected and not has(ROUTES[agent], rest)
            }

        if comparing and selected & {FINANCIAL, MARKET}:
            selected.add(COMPETITOR)

        return [agent for agent in AGENT_ORDER if agent in selected]

    # Periods

    @staticmethod
    def explicit_fiscal_year(question):
        years = set(
            re.findall(
                r"\b(?:fy|fiscal(?:\s+year)?)\s*[- ]?(20\d{2})\b",
                question,
                re.I,
            )
        )
        if len(years) > 1:
            raise PlanningError("Ask about one fiscal year at a time.")
        return int(years.pop()) if years else None

    @staticmethod
    def explicit_period(question, as_of):
        dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", question)
        if dates:
            if len(dates) != 2:
                raise PlanningError(
                    "Give both a start and an end date (YYYY-MM-DD)."
                )
            try:
                start, end = map(date.fromisoformat, dates)
                return ResearchPeriod(start=start, end=min(end, as_of))
            except ValueError as error:
                raise PlanningError("The date range is not valid.") from error

        trailing = re.search(
            r"\b(?:last|past|trailing)\s+(\d{1,4})\s+"
            r"(day|week|month|year)s?\b",
            question,
            re.I,
        )
        if trailing:
            days = int(trailing.group(1)) * {
                "day": 1, "week": 7, "month": 30, "year": 365,
            }[trailing.group(2).lower()]
            if not 1 <= days <= 3650:
                raise PlanningError("Ask for a period of up to ten years.")
            return ResearchPeriod(
                start=as_of - timedelta(days=days - 1), end=as_of
            )

        if has(r"ytd|year to date|this year", question):
            return ResearchPeriod(start=date(as_of.year, 1, 1), end=as_of)

        without_fiscal = re.sub(
            r"\b(?:fy|fiscal(?:\s+year)?)\s*[- ]?20\d{2}\b",
            " ",
            question,
            flags=re.I,
        )
        years = set(re.findall(r"\b20\d{2}\b", without_fiscal))
        if len(years) > 1:
            raise PlanningError("Ask about one calendar year at a time.")
        if years:
            year = int(years.pop())
            if year > as_of.year:
                raise PlanningError(
                    f"{year} is after the cutoff date {as_of}."
                )
            return ResearchPeriod(
                start=date(year, 1, 1), end=min(date(year, 12, 31), as_of)
            )
        return None

    @staticmethod
    def describe_years(years, ends):
        return ", ".join(
            f"{ticker} FY{year}"
            + (
                f" (ended {ends[ticker][year]})"
                if year in ends.get(ticker, {})
                else ""
            )
            for ticker, year in years.items()
        )

    def resolve_fiscal_years(self, question, tickers, as_of, period):
        """Pick a fiscal year per company. Return (years, notes).

        Fiscal year numbers do not line up across companies: NVDA FY2025
        ended in January 2025 and AMD FY2025 in December 2025. Unless the
        question names a fiscal year, companies are matched by the date
        their year ended.
        """
        ends = self.coverage.fiscal_year_ends(tickers, as_of)
        named = self.explicit_fiscal_year(question)

        if named is not None:
            if named > as_of.year:
                raise PlanningError(
                    f"FY{named} is after the cutoff date {as_of}."
                )
            years = dict.fromkeys(tickers, named)
            dates = [
                ends[ticker][named]
                for ticker in tickers
                if named in ends.get(ticker, {})
            ]
            if dates and (max(dates) - min(dates)).days > (
                FISCAL_YEAR_GAP_WARNING_DAYS
            ):
                return years, [
                    (
                        None,
                        f"FY{named} covers different months at each company: "
                        f"{self.describe_years(years, ends)}. Leave out the "
                        "fiscal year to compare years that line up.",
                    )
                ]
            return years, []

        calendar_year = None
        if (
            period
            and (period.start.month, period.start.day) == (1, 1)
            and period.start.year == period.end.year
            and period.start.year < as_of.year
        ):
            calendar_year = period.start.year

        missing = [ticker for ticker in tickers if not ends.get(ticker)]
        if missing:
            year = calendar_year or as_of.year - 1
            return dict.fromkeys(tickers, year), [
                (
                    "FY",
                    f"Used fiscal year {year}. Filed years could not be read "
                    f"from local data for {', '.join(missing)}.",
                )
            ]

        if calendar_year:
            target = date(calendar_year, 12, 31)
        else:
            # The company with the oldest latest year sets the period.
            target = min(max(ends[ticker].values()) for ticker in tickers)
        # June year ends sit halfway between two Decembers. Aiming a month
        # early settles those on the year that had already ended.
        target -= timedelta(days=30)

        years = {
            ticker: min(
                ends[ticker],
                key=lambda year: abs(ends[ticker][year] - target),
            )
            for ticker in tickers
        }
        described = self.describe_years(years, ends)
        if calendar_year:
            note = f"For {calendar_year}, used the closest fiscal years: "
        elif len(tickers) > 1:
            note = "Used the latest fiscal years that line up: "
        else:
            note = "Used the latest fiscal year filed by the cutoff date: "
        return years, [("FY", f"{note}{described}.")]

    def resolve_periods(self, question, tickers, as_of, plan, agents):
        """Set the plan's periods. Return the period the question named and
        notes on assumptions. Each note is paired with the text that shows
        a task relies on it, or None if it always applies.
        """
        notes = []
        explicit = self.explicit_period(question, as_of)

        if {FINANCIAL, RISK, COMPETITOR} & set(agents):
            plan.fiscal_years, notes = self.resolve_fiscal_years(
                question, tickers, as_of, explicit
            )

        if {MARKET, RISK, COMPETITOR} & set(agents):
            last_price = self.coverage.latest_price_date(tickers, as_of)
            if explicit:
                end = explicit.end
                # The market risk engine rejects periods with missing
                # trading days, so stop where the data stops.
                if last_price and explicit.start <= last_price < end:
                    end = last_price
                    if (explicit.end - last_price).days > 4:
                        notes.append(
                            (
                                f"to {end}",
                                f"Market figures stop at {last_price}, "
                                "the last stored price.",
                            )
                        )
                plan.market_period = ResearchPeriod(
                    start=explicit.start, end=end
                )
            else:
                end = last_price or as_of
                plan.market_period = ResearchPeriod(
                    start=end - timedelta(days=DEFAULT_MARKET_WINDOW_DAYS - 1),
                    end=end,
                )
                notes.append(
                    (
                        f"to {end}",
                        f"Used {plan.market_period.start} to {end} for "
                        "market figures because the question names no dates.",
                    )
                )
        return explicit, notes

    # Task questions

    def accepts(self, agent, question, tickers, as_of):
        """Does this specialist's own resolver accept the question?"""
        try:
            if agent == FINANCIAL:
                request = SupervisorTaskRequest(question, tickers, as_of)
                return self.financial.resolve(request).resolved
            if agent == MARKET:
                context = MarketSecurityContext(
                    request_id="plan", as_of=as_of, tickers=tuple(tickers)
                )
                return self.market.resolve(question, context).resolved
            if agent == RISK:
                context = RiskResearchContext(
                    as_of=as_of, tickers=tuple(tickers)
                )
                return (
                    self.risk.resolve(question, context).status == "resolved"
                )
            if agent == COMPETITOR:
                context = CompetitorSecurityContext(
                    as_of=as_of, allowed_tickers=tuple(tickers)
                )
                return (
                    self.competitor.resolve(question, context).status
                    == "resolved"
                )
        except ValueError:
            return False
        return False

    def financial_questions(self, question, tickers, plan):
        metrics = extract_metrics(question)
        questions = []
        quarterly = has(r"quarter\w*|q[1-4]", question)

        for ticker in tickers:
            year = plan.fiscal_years[ticker]
            if quarterly:
                metric = next(
                    (item for item in metrics if item in GROWTH_METRICS),
                    "revenue",
                )
                name = METRIC_ALIASES[metric][0]
                questions.append(
                    ([ticker], f"Retrieve {ticker} FY{year} quarterly {name}")
                )
                continue
            questions.append(
                ([ticker], f"Retrieve {ticker} FY{year} financial statement")
            )
            growth = [item for item in metrics if item in GROWTH_METRICS]
            for metric in dict.fromkeys(["revenue", *growth]):
                name = METRIC_ALIASES[metric][0]
                questions.append(
                    (
                        [ticker],
                        f"Calculate {ticker} FY{year} annual {name} growth",
                    )
                )
        return questions

    def market_questions(self, question, tickers, plan):
        period = f"from {plan.market_period.start} to {plan.market_period.end}"
        names = " and ".join(tickers)
        intent = self.market_router.route(question).intent

        if intent == MarketIntent.TECHNICAL:
            return [
                ([ticker], f"Show {ticker} technical indicators {period}")
                for ticker in tickers
            ]
        if intent == MarketIntent.PORTFOLIO and len(tickers) > 1:
            return [(tickers, f"Analyze {names} portfolio {period}")]
        if intent == MarketIntent.CORRELATION and len(tickers) > 1:
            return [(tickers, f"Calculate {names} correlation {period}")]
        if len(tickers) > 1:
            return [(tickers, f"Compare {names} returns {period}")]
        return [(tickers, f"Calculate {names} performance {period}")]

    def risk_questions(self, question, tickers, plan, as_of, deep):
        period = f"from {plan.market_period.start} to {plan.market_period.end}"
        names = " and ".join(tickers)
        market = [(tickers, f"Assess {names} market risk {period}")]
        # One request covers one fiscal year.
        by_year = {}
        for ticker in tickers:
            by_year.setdefault(plan.fiscal_years[ticker], []).append(ticker)
        financial = [
            (
                group,
                f"Assess {' and '.join(group)} financial risk for FY{year}",
            )
            for year, group in by_year.items()
        ]

        only_market = has(r"(?:market|volatility|tail)\s+risks?", question)
        only_financial = has(r"financial\s+risks?", question)
        if only_market != only_financial:
            questions = market if only_market else financial
        else:
            questions = financial + market

        if deep:
            start = as_of - timedelta(days=DEFAULT_DISCLOSURE_WINDOW_DAYS)
            questions.append(
                (
                    tickers,
                    f"Assess {names} business risk from {start} to {as_of}",
                )
            )
        return questions

    def competitor_questions(self, question, tickers, plan, agents, deep):
        names = " and ".join(tickers)
        questions = []
        if FINANCIAL in agents:
            years = set(plan.fiscal_years.values())
            if len(years) == 1:
                questions.append(
                    f"Compare {names} FY{years.pop()} {PEER_FINANCIALS}"
                )
            else:
                plan.warnings.append(
                    "The competitor analyst did not double-check the "
                    "financials. It can only compare the same fiscal year "
                    "number, and these companies' years are numbered "
                    "differently."
                )
        if MARKET in agents:
            questions.append(
                f"Compare {names} stock returns from "
                f"{plan.market_period.start} to {plan.market_period.end}"
            )
        if deep:
            questions.append(
                f"Compare {names} competitive advantages "
                "and competitive threats"
            )
        return [(tickers, item) for item in questions]

    def sec_questions(self, question, tickers):
        topics = [
            topic for pattern, topic in SEC_TOPICS if has(pattern, question)
        ]
        if len(tickers) == 1 and topics:
            return [(tickers, question)]
        topics = (topics or list(DEFAULT_SEC_TOPICS))[:MAX_SEC_TOPICS]
        if len(tickers) > 2:
            # Each question is a slow model call.
            topics = topics[:1]
        return [
            ([ticker], f"What risks related to {topic} does {ticker} disclose?")
            if topic != "business strategy"
            else ([ticker], f"What does {ticker} disclose about {topic}?")
            for ticker in tickers
            for topic in topics
        ]

    # Entry point

    def plan(self, request) -> SupervisorPlan:
        question = request.question
        as_of = request.as_of

        if re.search(OVERRIDE, question, re.I | re.S):
            raise PermissionError(
                "The question tries to change the research rules."
            )
        if has(ADVICE, question):
            raise PlanningError(
                "I can report historical evidence. I can't forecast or give "
                "buy or sell advice. Try asking about results, risks or "
                "past performance."
            )

        named = extract_tickers(question)
        if request.tickers and not set(named) <= set(request.tickers):
            raise PermissionError(
                "The question names a company outside the selected ones."
            )
        # Keep the order used in the question: the first is the target.
        tickers = named + [
            ticker for ticker in request.tickers if ticker not in named
        ]
        if not tickers:
            raise PlanningError(
                "Name at least one supported company: "
                "AAPL, AMD, GOOGL, MSFT or NVDA."
            )

        plan = SupervisorPlan()
        deep = request.mode == "deep"
        agents = self.select_agents(question, tickers)
        if deep and SEC not in agents:
            agents.append(SEC)
        explicit, notes = self.resolve_periods(
            question, tickers, as_of, plan, agents
        )

        news_period = explicit or ResearchPeriod(
            start=as_of - timedelta(days=DEFAULT_NEWS_WINDOW_DAYS - 1),
            end=as_of,
        )
        # Old filings can describe rules or suppliers that have changed.
        filing_period = explicit or ResearchPeriod(
            start=as_of - timedelta(days=DEFAULT_DISCLOSURE_WINDOW_DAYS),
            end=as_of,
        )
        periods = {NEWS: news_period, SEC: filing_period}

        tasks = []
        for agent in agents:
            if agent == NEWS:
                pairs = [(tickers, question)]
            elif agent == SEC:
                pairs = self.sec_questions(question, tickers)
            elif self.accepts(agent, question, tickers, as_of):
                pairs = [(tickers, question)]
            elif agent == FINANCIAL:
                pairs = self.financial_questions(question, tickers, plan)
            elif agent == MARKET:
                pairs = self.market_questions(question, tickers, plan)
            elif agent == RISK:
                pairs = self.risk_questions(
                    question, tickers, plan, as_of, deep
                )
            else:
                pairs = self.competitor_questions(
                    question, tickers, plan, agents, deep
                )
            for scope, text in dict.fromkeys(
                (tuple(scope), text) for scope, text in pairs
            ):
                tasks.append(
                    SupervisorTask(
                        task_id=f"T{len(tasks) + 1:02d}",
                        agent=agent,
                        question=text,
                        tickers=list(scope),
                        period=periods.get(agent),
                    )
                )

        # Report an assumed period only if a task relies on it.
        plan.assumptions = [
            note
            for used, note in notes
            if used is None
            or (
                used not in question
                and any(used in task.question for task in tasks)
            )
        ]
        if SEC in agents and not any(
            has(pattern, question) for pattern, _ in SEC_TOPICS
        ):
            searched = DEFAULT_SEC_TOPICS[: 1 if len(tickers) > 2 else None]
            plan.assumptions.append(
                f"Searched filings for these risks: {'; '.join(searched)}. "
                "Name a topic to search for something else."
            )
        if SEC in agents and not explicit:
            plan.assumptions.append(
                f"Used filings from {filing_period.start} onward."
            )
        if NEWS in agents and not explicit:
            plan.assumptions.append(
                f"Searched news from {news_period.start} to {as_of}."
            )

        if len(tasks) > SUPERVISOR_MAX_TASKS:
            plan.warnings.append(
                f"Ran the first {SUPERVISOR_MAX_TASKS} of {len(tasks)} "
                "planned tasks. Ask about fewer companies for full coverage."
            )
        plan.tasks = tasks[:SUPERVISOR_MAX_TASKS]
        return plan


class SupervisorTaskRequest:
    """The three fields the financial resolver reads."""

    def __init__(self, question, tickers, as_of):
        self.question = question
        self.tickers = tickers
        self.as_of = as_of
