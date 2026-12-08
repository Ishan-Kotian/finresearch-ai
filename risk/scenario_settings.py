SCENARIO_VERSION = "1.0.0"

SCENARIO_PRESETS = {
    "base_case": {
        "revenue_shock": 0.0,
        "margin_shock_bps": 0,
        "equity_shock": 0.0,
    },
    "mild_slowdown": {
        "revenue_shock": -0.05,
        "margin_shock_bps": -100,
        "equity_shock": -0.10,
    },
    "recession": {
        "revenue_shock": -0.15,
        "margin_shock_bps": -300,
        "equity_shock": -0.25,
    },
    "severe_recession": {
        "revenue_shock": -0.30,
        "margin_shock_bps": -700,
        "equity_shock": -0.40,
    },
    "technology_selloff": {
        "revenue_shock": -0.20,
        "margin_shock_bps": -500,
        "equity_shock": -0.35,
    },
    "extreme_stress": {
        "revenue_shock": -0.40,
        "margin_shock_bps": -1000,
        "equity_shock": -0.60,
    },
    "recovery": {
        "revenue_shock": 0.15,
        "margin_shock_bps": 200,
        "equity_shock": 0.20,
    },
}

SCENARIO_LIMITATIONS = (
    "Scenarios are hypothetical and not forecasts.",
    "Scenario assumptions are not probability calibrated.",
    "Revenue and operating margin shocks are exogenous.",
    "Taxes, financing costs and management responses are excluded.",
    "Portfolio simulations assume static long-only exposures.",
    "Transaction costs and taxes are excluded.",
    "Missing financial inputs are not imputed.",
    "Scenario results are not investment recommendations.",
)
