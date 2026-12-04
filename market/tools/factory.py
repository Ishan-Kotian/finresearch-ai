from market.tools.registry import (
    MarketToolRegistry,
    MarketToolDefinition,
)

from market.tools.handlers import MarketToolHandlers

from market.tools.inputs import (
    HistoryToolInput,
    PerformanceToolInput,
    TechnicalToolInput,
    ComparisonToolInput,
    RelativePerformanceToolInput,
)


def build_market_tool_registry(store=None):

    handlers = MarketToolHandlers(store=store)

    registry = MarketToolRegistry()

    definitions = [

        (
            "get_market_history",
            "Retrieve historical daily OHLCV observations.",
            HistoryToolInput,
            handlers.get_market_history,
        ),

        (
            "calculate_market_performance",
            "Calculate historical returns, volatility, "
            "Sharpe ratio, drawdown and tail risk.",
            PerformanceToolInput,
            handlers.calculate_market_performance,
        ),

        (
            "get_technical_indicators",
            "Calculate historical technical indicators "
            "including SMA, EMA, RSI, MACD and ATR.",
            TechnicalToolInput,
            handlers.get_technical_indicators,
        ),

        (
            "compare_market_performance",
            "Compare historical company performance "
            "using aligned observations.",
            ComparisonToolInput,
            handlers.compare_market_performance,
        ),

        (
            "calculate_correlation_matrix",
            "Calculate correlation and annualized "
            "covariance matrices.",
            ComparisonToolInput,
            handlers.calculate_correlation_matrix,
        ),

        (
            "analyze_portfolio_risk",
            "Calculate hypothetical portfolio returns, "
            "volatility, diversification and risk attribution.",
            ComparisonToolInput,
            handlers.analyze_portfolio_risk,
        ),

        (
            "calculate_relative_performance",
            "Calculate beta, relative returns, tracking "
            "error and information ratio against an "
            "explicit benchmark.",
            RelativePerformanceToolInput,
            handlers.calculate_relative_performance,
        ),
    ]

    for name, description, schema, handler in definitions:

        registry.register(

            MarketToolDefinition(
                name=name,
                description=description,
                input_schema=schema,
                handler=handler,
            )
        )

    return registry
