import json

from collections import defaultdict

import pandas as pd

from segments.schemas import DimensionalFact

from segments.settings import SEGMENT_FACTS_PATH


class SegmentFactStore:

    def __init__(self, facts):

        self.facts = tuple(facts)

    @classmethod
    def from_parquet(cls, path=SEGMENT_FACTS_PATH):

        frame = pd.read_parquet(path)

        facts = []

        for record in frame.to_dict("records"):

            record["dimensions"] = json.loads(
                record["dimensions"]
            )

            facts.append(
                DimensionalFact.model_validate(record)
            )

        return cls(facts)

    def retrieve(
        self,
        *,
        ticker,
        concept,
        dimensions,
        start_date,
        end_date,
        as_of,
        accession=None,
    ):

        eligible = [

            fact

            for fact in self.facts

            if fact.ticker == ticker

            and fact.concept == concept

            and fact.dimensions == dimensions

            and fact.start_date == start_date

            and fact.end_date == end_date

            and fact.filing_date <= as_of

            and (
                accession is None
                or fact.accession == accession
            )
        ]

        if not eligible:

            return {
                "status": "unavailable",
                "fact": None,
            }

        latest_date = max(
            fact.filing_date for fact in eligible
        )

        latest = [
            fact for fact in eligible
            if fact.filing_date == latest_date
        ]

        values = {
            fact.value for fact in latest
        }

        if len(values) != 1:

            return {
                "status": "blocked",
                "fact": None,
                "reason": "Conflicting latest facts",
            }

        selected = sorted(
            latest,
            key=lambda fact: (
                fact.accession,
                fact.fact_id,
            ),
        )[0]

        return {
            "status": "found",
            "fact": selected,
        }

    def candidate_filings(self, request):

        grouped = defaultdict(set)

        for fact in self.facts:

            if (
                fact.ticker == request.ticker
                and fact.start_date == request.start_date
                and fact.end_date == request.end_date
                and fact.filing_date <= request.as_of
                and fact.concept.endswith(
                    ":" + request.revenue_concept
                )
            ):

                grouped[fact.filing_date].add(
                    fact.accession
                )

        return [
            (filing_date, sorted(accessions))

            for filing_date, accessions in sorted(
                grouped.items(),
                reverse=True,
            )
        ]
