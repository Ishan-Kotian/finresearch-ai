import argparse
import json

from datetime import date

from risk.settings import RISK_OUTPUT_DIR

from risk.scenario_engine import (
    FinancialScenarioEngine,
    get_scenario,
)

from risk.scenario_schemas import (
    FinancialScenarioRequest,
)

from risk.scenario_settings import (
    SCENARIO_PRESETS,
)

from risk.scenario_sensitivity import (
    build_sensitivity_matrix,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ticker",
        required=True,
    )

    parser.add_argument(
        "--fiscal-year",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--as-of",
        required=True,
    )

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_PRESETS),
        default="recession",
    )

    args = parser.parse_args()

    request = FinancialScenarioRequest(
        ticker=args.ticker,
        fiscal_year=args.fiscal_year,
        as_of=date.fromisoformat(args.as_of),
        assumptions=get_scenario(args.scenario),
    )

    result = FinancialScenarioEngine().analyze(
        request
    )

    print("\nFINRESEARCH AI")
    print("SCENARIO ANALYSIS")

    print("\nCompany:", request.ticker)
    print("Fiscal year:", request.fiscal_year)
    print("Scenario:", request.assumptions.name)
    print("Status:", result.status)

    if result.impact is not None:

        impact = result.impact

        for name, value in [
            ("Baseline revenue", impact.baseline_revenue),
            ("Stressed revenue", impact.stressed_revenue),
            (
                "Baseline operating income",
                impact.baseline_operating_income,
            ),
            (
                "Stressed operating income",
                impact.stressed_operating_income,
            ),
            (
                "Operating income change",
                impact.operating_income_change,
            ),
        ]:

            print(
                f"{name:30s}: "
                f"${value / 1000000000:,.3f}B"
            )

        if impact.operating_income_change_pct is not None:

            print(
                "Operating income change:",
                f"{impact.operating_income_change_pct:.2%}",
            )

        print(
            "Stressed current ratio:",
            impact.stressed_current_ratio,
        )

    for warning in result.warnings:
        print("WARNING:", warning)

    RISK_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = result.model_dump(mode="json")

    if result.baseline is not None:

        output["sensitivity_matrix"] = (
            build_sensitivity_matrix(
                result.baseline
            )
        )

    path = (
        RISK_OUTPUT_DIR
        / "latest_scenario_analysis.json"
    )

    path.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False,
        )
    )

    print("\nEvidence records:", len(result.evidence))

    print("Saved:", path)


if __name__ == "__main__":

    main()
