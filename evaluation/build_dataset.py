import json
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from config.settings import (
    EVALUATION_DIR,
    EVALUATION_QUERIES_PATH,
    EVALUATION_DATASET_VERSION,
)


# ==========================================
# EVALUATION QUERY SCHEMA
# ==========================================

class EvaluationQuery(BaseModel):

    query_id: str
    ticker: str
    query: str
    category: str

    difficulty: Literal[
        "easy",
        "medium",
        "hard",
    ]

    expected_evidence: str

    split: Literal[
        "development",
        "test",
    ]

    forms: list[str] = Field(
        default_factory=lambda: ["10-K", "10-Q"]
    )


# ==========================================
# FINANCIAL RESEARCH QUESTIONS
# ==========================================

QUESTION_BANK = {

    "NVDA": [

        (
            "revenue",
            "medium",
            "What factors drive NVIDIA's data center revenue growth?",
            "Data center revenue and growth drivers",
        ),

        (
            "regulation",
            "hard",
            "How do export restrictions affect NVIDIA's business?",
            "Export controls and associated business risks",
        ),

        (
            "supply_chain",
            "medium",
            "What manufacturing and supply chain dependencies does NVIDIA disclose?",
            "Third-party manufacturing and supply dependencies",
        ),

        (
            "profitability",
            "medium",
            "What factors influence NVIDIA's gross margins?",
            "Gross margin drivers and cost pressures",
        ),

        (
            "competition",
            "hard",
            "What competitive threats does NVIDIA face in accelerated computing?",
            "Competitive products and market threats",
        ),

        (
            "research_development",
            "easy",
            "What research and development activities does NVIDIA describe?",
            "Research and development activities",
        ),

        (
            "customer_risk",
            "hard",
            "What risks arise from NVIDIA's customer concentration?",
            "Customer concentration and related exposure",
        ),

        (
            "inventory",
            "medium",
            "How does NVIDIA describe inventory and purchase commitment risks?",
            "Inventory provisions and purchase commitments",
        ),

        (
            "business_strategy",
            "medium",
            "What role does networking play in NVIDIA's data center strategy?",
            "Networking products and data center strategy",
        ),

        (
            "capital_allocation",
            "easy",
            "What share repurchase and dividend activities does NVIDIA disclose?",
            "Share repurchases and dividends",
        ),
    ],

    "AAPL": [

        (
            "revenue",
            "medium",
            "What factors influence Apple's iPhone net sales?",
            "iPhone sales and revenue drivers",
        ),

        (
            "business_strategy",
            "medium",
            "What products and activities contribute to Apple's Services business?",
            "Services revenue components",
        ),

        (
            "geographic_risk",
            "hard",
            "What risks does Apple disclose regarding its business in Greater China?",
            "Greater China revenue and operating risks",
        ),

        (
            "profitability",
            "medium",
            "How do product and services mix affect Apple's gross margins?",
            "Product and services gross margin drivers",
        ),

        (
            "supply_chain",
            "hard",
            "What risks arise from Apple's outsourced manufacturing arrangements?",
            "Manufacturing partners and supply chain exposure",
        ),

        (
            "research_development",
            "easy",
            "What does Apple disclose about research and development expenditure?",
            "Research and development expenses",
        ),

        (
            "regulation",
            "hard",
            "What regulatory risks affect Apple's App Store and digital services?",
            "App Store regulation and legal proceedings",
        ),

        (
            "currency_risk",
            "medium",
            "How do foreign exchange fluctuations affect Apple's financial results?",
            "Currency exposure and financial effects",
        ),

        (
            "competition",
            "medium",
            "What competitive pressures does Apple identify in its product markets?",
            "Product competition and pricing pressures",
        ),

        (
            "capital_allocation",
            "easy",
            "What capital return activities does Apple disclose?",
            "Share repurchases and dividend payments",
        ),
    ],

    "MSFT": [

        (
            "revenue",
            "medium",
            "What factors drive Microsoft Azure and cloud services revenue growth?",
            "Azure and cloud services revenue drivers",
        ),

        (
            "capital_expenditure",
            "hard",
            "How do data center investments affect Microsoft's capital expenditure?",
            "Cloud infrastructure and capital expenditure",
        ),

        (
            "profitability",
            "medium",
            "What factors influence Microsoft's cloud gross margins?",
            "Cloud margins and infrastructure costs",
        ),

        (
            "business_strategy",
            "medium",
            "How does Microsoft describe artificial intelligence opportunities?",
            "AI products and business opportunities",
        ),

        (
            "cybersecurity",
            "hard",
            "What cybersecurity risks does Microsoft identify in its operations?",
            "Cybersecurity threats and operational risks",
        ),

        (
            "research_development",
            "easy",
            "What does Microsoft disclose about research and development spending?",
            "Research and development expenses",
        ),

        (
            "competition",
            "hard",
            "What competitive pressures does Microsoft face in cloud computing?",
            "Cloud competitors and competitive risks",
        ),

        (
            "revenue",
            "medium",
            "What factors drive Microsoft's commercial productivity business?",
            "Commercial productivity products and revenue drivers",
        ),

        (
            "business_strategy",
            "medium",
            "What factors affect Microsoft's gaming business performance?",
            "Gaming revenue and operating drivers",
        ),

        (
            "capital_allocation",
            "easy",
            "What dividends and share repurchases does Microsoft disclose?",
            "Dividends and share repurchases",
        ),
    ],

    "GOOGL": [

        (
            "revenue",
            "medium",
            "What factors influence Google Search advertising revenue?",
            "Search advertising revenue drivers",
        ),

        (
            "business_strategy",
            "medium",
            "What factors drive Google Cloud business growth?",
            "Google Cloud revenue and business drivers",
        ),

        (
            "capital_expenditure",
            "hard",
            "What infrastructure investments contribute to Alphabet's capital expenditure?",
            "Servers, data centers and infrastructure investment",
        ),

        (
            "profitability",
            "medium",
            "How do traffic acquisition costs affect Alphabet's financial performance?",
            "Traffic acquisition costs and margin effects",
        ),

        (
            "regulation",
            "hard",
            "What antitrust and competition-related legal risks does Alphabet disclose?",
            "Antitrust proceedings and regulatory exposure",
        ),

        (
            "research_development",
            "easy",
            "What does Alphabet disclose about research and development expenses?",
            "Research and development spending",
        ),

        (
            "competition",
            "hard",
            "What competitive risks does Alphabet identify from artificial intelligence?",
            "AI-related competition and technological disruption",
        ),

        (
            "revenue",
            "medium",
            "What factors influence YouTube advertising revenue?",
            "YouTube advertising performance",
        ),

        (
            "business_strategy",
            "medium",
            "How does Alphabet describe its Other Bets businesses?",
            "Other Bets operations and financial performance",
        ),

        (
            "capital_allocation",
            "easy",
            "What share repurchase activities does Alphabet disclose?",
            "Share repurchase programs and expenditure",
        ),
    ],

    "AMD": [

        (
            "revenue",
            "medium",
            "What factors drive AMD's data center segment revenue?",
            "Data center products and revenue drivers",
        ),

        (
            "business_strategy",
            "medium",
            "What artificial intelligence accelerator opportunities does AMD describe?",
            "AI accelerators and market opportunities",
        ),

        (
            "supply_chain",
            "hard",
            "What risks arise from AMD's reliance on third-party semiconductor manufacturers?",
            "Foundry dependencies and manufacturing risks",
        ),

        (
            "profitability",
            "medium",
            "What factors affect AMD's gross margins?",
            "Gross margin drivers and product mix",
        ),

        (
            "competition",
            "hard",
            "What competitive risks does AMD face in processors and graphics products?",
            "Processor and graphics market competition",
        ),

        (
            "research_development",
            "easy",
            "What does AMD disclose about research and development expenditure?",
            "Research and development expenses",
        ),

        (
            "regulation",
            "hard",
            "How do export control regulations affect AMD's business?",
            "Export controls and regulatory exposure",
        ),

        (
            "revenue",
            "medium",
            "What factors influence AMD's client segment revenue?",
            "Client processor revenue drivers",
        ),

        (
            "business_strategy",
            "medium",
            "What factors affect AMD's embedded segment performance?",
            "Embedded products and segment performance",
        ),

        (
            "capital_allocation",
            "easy",
            "What share repurchase activities does AMD disclose?",
            "Share repurchase programs",
        ),
    ],
}


# ==========================================
# BUILD EVALUATION DATASET
# ==========================================

def build_dataset():

    queries = []

    for ticker, questions in QUESTION_BANK.items():

        for index, item in enumerate(
            questions,
            start=1,
        ):

            category, difficulty, query, evidence = item

            record = EvaluationQuery(

                query_id=f"{ticker}-{index:03d}",

                ticker=ticker,

                query=query,

                category=category,

                difficulty=difficulty,

                expected_evidence=evidence,

                split=(
                    "development"
                    if index <= 6
                    else "test"
                ),
            )

            queries.append(record)

    return queries


# ==========================================
# DATASET VALIDATION
# ==========================================

def validate_dataset(queries):

    if len(queries) != 50:
        raise ValueError(
            "Expected exactly 50 queries"
        )

    query_ids = [
        item.query_id
        for item in queries
    ]

    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query IDs")

    normalized_queries = [
        " ".join(item.query.lower().split())
        for item in queries
    ]

    if len(normalized_queries) != len(
        set(normalized_queries)
    ):
        raise ValueError("Duplicate questions")

    company_counts = Counter(
        item.ticker
        for item in queries
    )

    if set(company_counts) != set(QUESTION_BANK):
        raise ValueError("Unexpected companies")

    if any(
        count != 10
        for count in company_counts.values()
    ):
        raise ValueError(
            "Expected 10 queries per company"
        )

    if any(
        not item.query.strip()
        or not item.expected_evidence.strip()
        for item in queries
    ):
        raise ValueError("Empty query or evidence")

    return True


# ==========================================
# SAVE DATASET
# ==========================================

def save_dataset(queries):

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with EVALUATION_QUERIES_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        for query in queries:

            file.write(
                query.model_dump_json() + "\n"
            )

    statistics = {

        "dataset_version": (
            EVALUATION_DATASET_VERSION
        ),

        "total_queries": len(queries),

        "companies": dict(
            Counter(
                item.ticker
                for item in queries
            )
        ),

        "categories": dict(
            Counter(
                item.category
                for item in queries
            )
        ),

        "difficulty": dict(
            Counter(
                item.difficulty
                for item in queries
            )
        ),

        "splits": dict(
            Counter(
                item.split
                for item in queries
            )
        ),
    }

    statistics_path = (
        EVALUATION_DIR
        / "dataset_statistics.json"
    )

    statistics_path.write_text(
        json.dumps(statistics, indent=2),
        encoding="utf-8",
    )

    print("\nFINANCIAL EVALUATION DATASET")
    print("=" * 60)

    print(
        json.dumps(statistics, indent=2)
    )

    print(
        f"\nDataset saved: "
        f"{EVALUATION_QUERIES_PATH}"
    )

    print(
        f"Statistics saved: "
        f"{statistics_path}"
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    queries = build_dataset()

    validate_dataset(queries)

    save_dataset(queries)


if __name__ == "__main__":

    main()