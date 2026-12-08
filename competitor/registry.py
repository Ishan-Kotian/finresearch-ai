from dataclasses import dataclass

from itertools import combinations

from types import MappingProxyType

from competitor.taxonomy import (
    Industry,
    BusinessDomain as D,
    RelationshipType as R,
)

from competitor.settings import (
    SUPPORTED_TICKERS,
    PEER_REGISTRY_VERSION,
)

from research.entities import COMPANY_NAMES


@dataclass(frozen=True)
class CompanyProfile:

    ticker: str

    name: str

    industry: Industry

    domains: frozenset[D]

    provenance: str = "manual_curated"

    version: str = PEER_REGISTRY_VERSION


@dataclass(frozen=True)
class PeerRelationship:

    company_a: str

    company_b: str

    relationship: R

    rationale: str

    provenance: str = "manual_curated"

    version: str = PEER_REGISTRY_VERSION


def profile(ticker, industry, domains):

    return CompanyProfile(
        ticker=ticker,
        name=COMPANY_NAMES[ticker],
        industry=industry,
        domains=frozenset(domains),
    )


COMPANY_REGISTRY = MappingProxyType({

    "NVDA": profile(
        "NVDA",
        Industry.SEMICONDUCTORS,
        [
            D.AI_INFRASTRUCTURE,
            D.DATA_CENTER,
            D.GPU,
            D.CPU,
            D.AI_SOFTWARE,
            D.GAMING,
            D.EMBEDDED_COMPUTING,
        ],
    ),

    "AMD": profile(
        "AMD",
        Industry.SEMICONDUCTORS,
        [
            D.AI_INFRASTRUCTURE,
            D.DATA_CENTER,
            D.GPU,
            D.CPU,
            D.GAMING,
            D.EMBEDDED_COMPUTING,
        ],
    ),

    "MSFT": profile(
        "MSFT",
        Industry.ENTERPRISE_SOFTWARE,
        [
            D.CLOUD,
            D.AI_INFRASTRUCTURE,
            D.AI_SOFTWARE,
            D.ENTERPRISE_SOFTWARE,
            D.OPERATING_SYSTEMS,
            D.GAMING,
            D.CONSUMER_DEVICES,
            D.SEARCH,
            D.ADVERTISING,
            D.CUSTOM_SILICON,
        ],
    ),

    "GOOGL": profile(
        "GOOGL",
        Industry.INTERNET_SERVICES,
        [
            D.CLOUD,
            D.AI_INFRASTRUCTURE,
            D.AI_SOFTWARE,
            D.SEARCH,
            D.ADVERTISING,
            D.OPERATING_SYSTEMS,
            D.CONSUMER_DEVICES,
            D.DIGITAL_SERVICES,
            D.CUSTOM_SILICON,
        ],
    ),

    "AAPL": profile(
        "AAPL",
        Industry.CONSUMER_TECHNOLOGY,
        [
            D.CONSUMER_DEVICES,
            D.OPERATING_SYSTEMS,
            D.DIGITAL_SERVICES,
            D.CUSTOM_SILICON,
            D.AI_SOFTWARE,
        ],
    ),
})


def pair_key(a, b):

    if a == b:
        raise ValueError("Self-comparison is invalid")

    return tuple(sorted((a, b)))


def relationship(a, b, kind, rationale):

    first, second = pair_key(a, b)

    return PeerRelationship(
        company_a=first,
        company_b=second,
        relationship=kind,
        rationale=rationale,
    )


RELATIONSHIPS = [

    relationship(
        "NVDA", "AMD", R.DIRECT,
        "Competition in GPUs, accelerated computing "
        "and selected data-center markets.",
    ),

    relationship(
        "MSFT", "GOOGL", R.DIRECT,
        "Competition in cloud computing, AI services "
        "and selected software markets.",
    ),

    relationship(
        "AAPL", "GOOGL", R.PARTIAL,
        "Overlap in mobile ecosystems, devices "
        "and digital services.",
    ),

    relationship(
        "AAPL", "MSFT", R.PARTIAL,
        "Overlap in personal computing, operating "
        "systems and software ecosystems.",
    ),

    relationship(
        "NVDA", "MSFT", R.ECOSYSTEM,
        "AI infrastructure supplier-customer relationships "
        "and potential custom silicon overlap.",
    ),

    relationship(
        "NVDA", "GOOGL", R.ECOSYSTEM,
        "AI infrastructure ecosystem and potential "
        "accelerator substitution.",
    ),

    relationship(
        "AMD", "MSFT", R.ECOSYSTEM,
        "Processor, cloud infrastructure and "
        "gaming ecosystem relationships.",
    ),

    relationship(
        "AMD", "GOOGL", R.ECOSYSTEM,
        "Data-center infrastructure and "
        "custom silicon ecosystem overlap.",
    ),

    relationship(
        "AAPL", "NVDA", R.CROSS_INDUSTRY,
        "Different primary businesses with selected "
        "computing and AI technology overlap.",
    ),

    relationship(
        "AAPL", "AMD", R.CROSS_INDUSTRY,
        "Different primary businesses with selected "
        "processor technology overlap.",
    ),
]


PEER_REGISTRY = MappingProxyType({
    pair_key(
        item.company_a,
        item.company_b,
    ): item
    for item in RELATIONSHIPS
})


def get_company(ticker):

    ticker = ticker.strip().upper()

    if ticker not in COMPANY_REGISTRY:
        raise ValueError("Unsupported company")

    return COMPANY_REGISTRY[ticker]


def get_relationship(a, b):

    first = get_company(a).ticker

    second = get_company(b).ticker

    return PEER_REGISTRY[
        pair_key(first, second)
    ]


def shared_domains(a, b):

    first = get_company(a)

    second = get_company(b)

    return first.domains & second.domains


def audit_registry():

    expected_pairs = {
        pair_key(a, b)
        for a, b in combinations(
            SUPPORTED_TICKERS,
            2,
        )
    }

    if set(COMPANY_REGISTRY) != set(
        SUPPORTED_TICKERS
    ):
        raise ValueError("Company universe mismatch")

    if set(PEER_REGISTRY) != expected_pairs:
        raise ValueError("Incomplete peer registry")

    if len(RELATIONSHIPS) != len(PEER_REGISTRY):
        raise ValueError("Duplicate peer relationships")

    for ticker, company in COMPANY_REGISTRY.items():

        if company.ticker != ticker:
            raise ValueError("Company identity mismatch")

        if not company.domains:
            raise ValueError("Missing business domains")

    return {
        "companies": len(COMPANY_REGISTRY),
        "relationships": len(PEER_REGISTRY),
        "version": PEER_REGISTRY_VERSION,
    }


audit_registry()
