from datetime import date
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from segments.settings import SUPPORTED_TICKERS


TAXONOMY_VERSION = "1.0.0"


class SegmentType(str, Enum):

    OPERATING = "operating_segment"

    GEOGRAPHIC_SEGMENT = "geographic_segment"

    GEOGRAPHIC_REVENUE = "geographic_revenue"

    PRODUCT = "product_revenue"

    END_MARKET = "end_market_revenue"

    OTHER = "other"


class TaxonomyModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )


class SegmentMember(TaxonomyModel):

    raw_member: str = Field(min_length=1)

    canonical_id: str = Field(
        pattern=r"^[a-z0-9_]+$"
    )

    display_name: str = Field(min_length=1)


class SegmentTaxonomy(TaxonomyModel):

    taxonomy_id: str

    ticker: str

    segment_type: SegmentType

    axis: str

    revenue_concept: str = (
        "RevenueFromContractWithCustomerExcludingAssessedTax"
    )

    reporting_definition_id: str

    members: tuple[SegmentMember, ...] = Field(
        min_length=1,
        max_length=100,
    )

    effective_start: date

    effective_end: date | None = None

    available_date: date

    source_accession: str

    source_url: str

    review_status: str = "unreviewed"

    @model_validator(mode="after")
    def validate_taxonomy(self):

        if self.ticker not in SUPPORTED_TICKERS:
            raise ValueError("Unsupported ticker")

        if (
            self.effective_end is not None
            and self.effective_end < self.effective_start
        ):
            raise ValueError("Invalid effective period")

        raw_members = [
            member.raw_member
            for member in self.members
        ]

        canonical_ids = [
            member.canonical_id
            for member in self.members
        ]

        if len(raw_members) != len(set(raw_members)):
            raise ValueError("Duplicate raw member")

        if len(canonical_ids) != len(set(canonical_ids)):
            raise ValueError("Duplicate canonical member")

        if self.review_status not in {
            "unreviewed", "reviewed"
        }:
            raise ValueError("Invalid review status")

        parsed = urlparse(self.source_url)

        if (
            parsed.scheme != "https"
            or parsed.netloc not in {
                "sec.gov", "www.sec.gov"
            }
            or not parsed.path.startswith("/Archives/")
        ):
            raise ValueError("Invalid source URL")

        return self

    def covers(self, start_date, end_date, as_of):

        return (
            self.effective_start <= start_date

            and (
                self.effective_end is None
                or end_date <= self.effective_end
            )

            and self.available_date <= as_of
        )


class TaxonomyRegistry(TaxonomyModel):

    version: str = TAXONOMY_VERSION

    taxonomies: tuple[SegmentTaxonomy, ...]

    @model_validator(mode="after")
    def validate_registry(self):

        ids = [
            taxonomy.taxonomy_id
            for taxonomy in self.taxonomies
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate taxonomy ID")

        return self

    @classmethod
    def from_json(cls, path):

        return cls.model_validate_json(
            Path(path).read_text()
        )

    def resolve(
        self,
        *,
        ticker,
        segment_type,
        start_date,
        end_date,
        as_of,
    ):

        candidates = [

            taxonomy

            for taxonomy in self.taxonomies

            if taxonomy.ticker == ticker

            and taxonomy.segment_type == segment_type

            and taxonomy.review_status == "reviewed"

            and taxonomy.covers(
                start_date,
                end_date,
                as_of,
            )
        ]

        if not candidates:
            raise ValueError(
                "No reviewed taxonomy available"
            )

        latest_date = max(
            item.available_date
            for item in candidates
        )

        latest = [
            item for item in candidates
            if item.available_date == latest_date
        ]

        if len(latest) != 1:
            raise ValueError(
                "Ambiguous taxonomy definition"
            )

        return latest[0]
