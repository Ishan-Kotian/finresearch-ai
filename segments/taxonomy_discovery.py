import json

from collections import defaultdict

from segments.store import SegmentFactStore

from segments.settings import SEGMENT_OUTPUT_DIR


def discover_taxonomies(store):

    groups = defaultdict(list)

    for fact in store.facts:

        if fact.metric != "revenue":
            continue

        if len(fact.dimensions) != 1:
            continue

        if fact.start_date is None:
            continue

        axis, member = next(
            iter(fact.dimensions.items())
        )

        key = (
            fact.ticker,
            fact.accession,
            fact.filing_date,
            fact.start_date,
            fact.end_date,
            fact.concept,
            axis,
        )

        groups[key].append(fact)

    candidates = []

    for key, facts in groups.items():

        (
            ticker,
            accession,
            filed,
            start,
            end,
            concept,
            axis,
        ) = key

        members = defaultdict(set)

        for fact in facts:

            member = fact.dimensions[axis]

            members[member].add(fact.value)

        conflicts = [
            member
            for member, values in members.items()
            if len(values) != 1
        ]

        candidates.append({
            "ticker": ticker,
            "accession": accession,
            "filing_date": filed.isoformat(),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "concept": concept,
            "axis": axis,
            "member_count": len(members),
            "members": {
                member: sorted(
                    str(value) for value in values
                )
                for member, values in members.items()
            },
            "conflicting_members": conflicts,
            "source_url": facts[0].source_url,
            "review_status": "unreviewed",
        })

    return sorted(
        candidates,
        key=lambda item: (
            item["ticker"],
            item["filing_date"],
            item["axis"],
            item["end_date"],
        ),
    )


def main():

    store = SegmentFactStore.from_parquet()

    candidates = discover_taxonomies(store)

    output = (
        SEGMENT_OUTPUT_DIR
        / "taxonomy_candidates.json"
    )

    output.write_text(
        json.dumps(candidates, indent=2)
    )

    print("Taxonomy candidates:", len(candidates))

    print("\nAxes by company:")

    for ticker in sorted({
        item["ticker"]
        for item in candidates
    }):

        axes = sorted({
            item["axis"]
            for item in candidates
            if item["ticker"] == ticker
        })

        print(f"\n{ticker}")

        for axis in axes:

            print(" ", axis)

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
