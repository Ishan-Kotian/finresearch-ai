import json
import time

from collections import Counter

from segments.store import SegmentFactStore

from segments.settings import SEGMENT_OUTPUT_DIR


def main():

    started = time.perf_counter()

    store = SegmentFactStore.from_parquet()

    load_latency = (
        time.perf_counter() - started
    ) * 1000

    facts = store.facts

    dimensional = [
        fact for fact in facts
        if fact.dimensions
    ]

    single_axis = [
        fact for fact in dimensional
        if len(fact.dimensions) == 1
    ]

    future_violations = sum(
        fact.end_date > fact.filing_date
        for fact in facts
    )

    duplicate_ids = (
        len(facts)
        - len({fact.fact_id for fact in facts})
    )

    axes = {
        (fact.ticker, axis)
        for fact in dimensional
        for axis in fact.dimensions
    }

    members = {
        (fact.ticker, axis, member)
        for fact in dimensional
        for axis, member in fact.dimensions.items()
    }

    report = {
        "total_facts": len(facts),
        "dimensional_facts": len(dimensional),
        "single_axis_facts": len(single_axis),
        "multi_axis_facts":
            len(dimensional) - len(single_axis),
        "consolidated_facts":
            len(facts) - len(dimensional),
        "unique_company_axes": len(axes),
        "unique_company_members": len(members),
        "companies": sorted({
            fact.ticker for fact in facts
        }),
        "facts_by_company": dict(
            Counter(fact.ticker for fact in facts)
        ),
        "facts_by_metric": dict(
            Counter(fact.metric for fact in facts)
        ),
        "future_period_violations": future_violations,
        "duplicate_fact_ids": duplicate_ids,
        "store_load_latency_ms": load_latency,
        "llm_calls": 0,
    }

    output = (
        SEGMENT_OUTPUT_DIR
        / "extraction_benchmark.json"
    )

    output.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if (
        not dimensional
        or future_violations
        or duplicate_ids
    ):

        raise SystemExit(
            "Extraction acceptance failed"
        )


if __name__ == "__main__":
    main()
