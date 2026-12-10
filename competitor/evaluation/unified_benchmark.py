import json
import statistics
import time

from pathlib import Path

from competitor.unified_engine import UnifiedCompetitorEngine

from competitor.unified_schemas import (
    UnifiedCompetitorRequest,
)


def main():

    engine = UnifiedCompetitorEngine()

    records = []

    for target, peer in [
        ("NVDA", "AMD"),
        ("AMD", "NVDA"),
        ("MSFT", "GOOGL"),
        ("GOOGL", "MSFT"),
    ]:

        for year in [2024, 2025]:

            request = UnifiedCompetitorRequest(
                question=f"Compare {target} and {peer}",
                target=target,
                peers=[peer],
                as_of="2026-11-04",
                financial={
                    "tickers": [target, peer],
                    "fiscal_year": year,
                    "as_of": "2026-11-04",
                    "metrics": ["revenue"],
                },
                market={
                    "target": target,
                    "peers": [peer],
                    "start_date": f"{year}-01-01",
                    "end_date": f"{year}-12-31",
                    "as_of": "2026-11-04",
                },
            )

            started = time.perf_counter()

            response = engine.analyze(request)

            latency = (
                time.perf_counter() - started
            ) * 1000

            restored = type(response).model_validate_json(
                response.model_dump_json()
            )

            records.append({
                "target": target,
                "peer": peer,
                "year": year,
                "status": restored.status.value,
                "coverage": restored.coverage.coverage_ratio,
                "latency_ms": latency,
                "domains": {
                    item.domain.value: item.status.value
                    for item in restored.results
                },
                "warnings": restored.warnings,
            })

    latencies = [
        item["latency_ms"]
        for item in records
    ]

    accepted = sum(
        item["status"] in {"success", "partial"}
        for item in records
    )

    full_coverage = sum(
        item["coverage"] == 1
        for item in records
    )

    failed_domains = sum(
        status == "failed"
        for item in records
        for status in item["domains"].values()
    )

    report = {
        "total_requests": len(records),
        "accepted_requests": accepted,
        "full_domain_coverage": full_coverage,
        "failed_domains": failed_domains,
        "mean_latency_ms": statistics.mean(latencies),
        "p95_latency_ms": statistics.quantiles(
            latencies,
            n=100,
            method="inclusive",
        )[94],
        "records": records,
    }

    output = Path(
        "data/competitor_intelligence/"
        "unified_benchmark.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if (
        accepted != len(records)
        or failed_domains
        or full_coverage != len(records)
    ):

        raise SystemExit(
            "Unified integration acceptance failed"
        )


if __name__ == "__main__":
    main()
