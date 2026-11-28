import hashlib
import re

from pathlib import Path
import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from pydantic import BaseModel


# ==========================================
# DOCUMENT SCHEMAS
# ==========================================

class DocumentSection(BaseModel):

    section_name: str
    text: str


class FinancialDocument(BaseModel):

    document_id: str
    ticker: str
    cik: str
    form: str
    filing_date: str
    report_date: str | None = None
    accession: str
    source_url: str
    local_path: str

    sections: list[DocumentSection]


# ==========================================
# SEC SECTION MAPPING
# ==========================================

ANNUAL_SECTIONS = {
    "1": "business_overview",
    "1A": "risk_factors",
    "1B": "unresolved_staff_comments",
    "1C": "cybersecurity",
    "2": "properties",
    "3": "legal_proceedings",
    "4": "mine_safety",
    "5": "market_information",
    "6": "reserved",
    "7": "management_discussion",
    "7A": "market_risk_disclosures",
    "8": "financial_statements",
    "9": "accounting_disagreements",
    "9A": "internal_controls",
    "9B": "other_information",
    "9C": "foreign_jurisdictions",
    "10": "corporate_governance",
    "11": "executive_compensation",
    "12": "security_ownership",
    "13": "related_transactions",
    "14": "accounting_fees",
    "15": "exhibits",
    "16": "form_summary",
}


QUARTERLY_SECTIONS = {
    ("I", "1"): "financial_statements",
    ("I", "2"): "management_discussion",
    ("I", "3"): "market_risk_disclosures",
    ("I", "4"): "internal_controls",

    ("II", "1"): "legal_proceedings",
    ("II", "1A"): "risk_factors",
    ("II", "2"): "equity_securities",
    ("II", "3"): "defaults",
    ("II", "4"): "mine_safety",
    ("II", "5"): "other_information",
    ("II", "6"): "exhibits",
}


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text: str) -> str:

    text = text.replace("\xa0", " ")

    text = text.replace("\u200b", "")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# DOCUMENT ID GENERATION
# ==========================================

def generate_document_id(
    ticker: str,
    accession: str
) -> str:

    raw_id = f"{ticker}|{accession}"

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()


# ==========================================
# HTML EXTRACTION
# ==========================================

def extract_blocks(html_path: Path) -> list[str]:

    html = html_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    with warnings.catch_warnings():
        warnings.simplefilter(
        "ignore",
        XMLParsedAsHTMLWarning
        )
        soup = BeautifulSoup(html, "lxml")

    # Remove unwanted HTML elements.

    for tag in soup.find_all([
        "script",
        "style",
        "noscript",
        "head",
        "ix:header",
        "ix:hidden",
    ]):
        tag.decompose()

    # Remove hidden content.

    for tag in soup.select("[hidden]"):
        tag.decompose()

    for tag in soup.find_all(
        style=re.compile(
            r"display\s*:\s*none",
            re.IGNORECASE
        )
    ):
        tag.decompose()

    blocks = []

    for tag in soup.find_all([
        "p",
        "div",
        "h1",
        "h2",
        "h3",
        "h4",
        "li",
        "tr",
    ]):

        # Preserve financial table rows.

        if tag.name == "tr":

            cells = [
                normalize_text(
                    cell.get_text(" ", strip=True)
                )

                for cell in tag.find_all(
                    ["td", "th"],
                    recursive=False
                )
            ]

            if cells and any(cells):

                blocks.append(
                    " | ".join(cells)
                )

            continue

        # Prevent duplicate table content.

        if tag.find_parent("table"):
            continue

        # Prevent duplicated nested paragraphs.

        if tag.find([
            "p",
            "div",
            "h1",
            "h2",
            "h3",
            "h4",
            "li",
            "tr",
        ]):
            continue

        text = normalize_text(
            tag.get_text(" ", strip=True)
        )

        if text:
            blocks.append(text)

    # Remove consecutive duplicate blocks.

    cleaned = []

    for block in blocks:

        if not cleaned or block != cleaned[-1]:

            cleaned.append(block)

    return cleaned


# ==========================================
# SECTION DETECTION
# ==========================================

def detect_section(
    text: str,
    form: str,
    part: str
) -> str | None:

    if len(text) > 180:
        return None

    match = re.match(
        r"^ITEM\s+(\d+[A-Z]?)\b[\s.:\-–—]*",
        text,
        re.IGNORECASE
    )

    if not match:
        return None

    item = match.group(1).upper()

    if form.startswith("10-K"):

        return ANNUAL_SECTIONS.get(item)

    if form.startswith("10-Q"):

        return QUARTERLY_SECTIONS.get(
            (part, item)
        )

    return None


# ==========================================
# SECTION EXTRACTION
# ==========================================

def extract_sections(
    blocks: list[str],
    form: str
) -> list[DocumentSection]:

    sections = []

    current_section = "general_disclosures"

    current_part = "I"

    buffer = []

    def flush():

        if not buffer:
            return

        text = "\n".join(buffer).strip()

        if len(text) >= 100:

            sections.append(
                DocumentSection(
                    section_name=current_section,
                    text=text
                )
            )

        buffer.clear()

    for block in blocks:

        part_match = re.match(
            r"^PART\s+(II|I)\b",
            block,
            re.IGNORECASE
        )

        if part_match and len(block) <= 100:

            flush()

            current_part = (
                part_match.group(1).upper()
            )

            current_section = "general_disclosures"

        detected = detect_section(
            block,
            form,
            current_part
        )

        if detected:

            flush()

            current_section = detected

        buffer.append(block)

    flush()

    return sections


# ==========================================
# COMPLETE DOCUMENT PARSER
# ==========================================

def parse_document(
    html_path: Path,
    metadata: dict
) -> FinancialDocument:

    blocks = extract_blocks(html_path)

    sections = extract_sections(
        blocks,
        metadata["form"]
    )

    if not sections:

        raise ValueError(
            f"No readable sections: {html_path}"
        )

    return FinancialDocument(

        document_id=generate_document_id(
            metadata["ticker"],
            metadata["accession"]
        ),

        ticker=metadata["ticker"],

        cik=str(metadata["cik"]),

        form=metadata["form"],

        filing_date=str(
            metadata["filing_date"]
        ),

        report_date=(
            str(metadata["report_date"])
            if metadata.get("report_date")
            else None
        ),

        accession=metadata["accession"],

        source_url=metadata["source_url"],

        local_path=metadata["local_path"],

        sections=sections
    )