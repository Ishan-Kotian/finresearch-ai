
import os
import sys
import shutil
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import streamlit as st


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import EVALUATION_LABELS_PATH


GRADES = {
    0: "Irrelevant",
    1: "Marginally relevant",
    2: "Relevant",
    3: "Highly relevant",
}

GRADE_DESCRIPTIONS = {
    0: "Does not address the research question.",
    1: "Provides limited or indirect background.",
    2: "Provides useful evidence addressing the question.",
    3: "Directly and substantively answers the question.",
}


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FinResearch AI - Annotation",
    page_icon="📊",
    layout="wide",
)


# ==========================================
# LOAD AND VALIDATE LABELS
# ==========================================

def load_labels():

    if not EVALUATION_LABELS_PATH.exists():
        raise FileNotFoundError(
            "Annotation dataset not found"
        )

    df = pd.read_csv(
        EVALUATION_LABELS_PATH,
        keep_default_na=False,
    )

    required_columns = {
        "annotation_id",
        "query_id",
        "query",
        "ticker",
        "split",
        "chunk_id",
        "text",
        "source_url",
        "relevance",
        "annotator_notes",
        "expected_evidence",
        "category",
        "difficulty",
        "form",
        "filing_date",
        "section_name",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df["annotation_id"].duplicated().any():
        raise ValueError(
            "Duplicate annotation IDs"
        )

    if df.duplicated(
        ["query_id", "chunk_id"]
    ).any():
        raise ValueError(
            "Duplicate evidence records"
        )

    raw_labels = df["relevance"].astype(str).str.strip()

    numeric_labels = pd.to_numeric(
        raw_labels.replace("", pd.NA),
        errors="coerce",
    )

    invalid = (
        raw_labels.ne("")
        & ~numeric_labels.isin([0, 1, 2, 3])
    )

    if invalid.any():
        raise ValueError(
            "Invalid relevance grades detected"
        )

    df["relevance"] = numeric_labels.astype("Int64")

    if "annotated_at" not in df.columns:
        df["annotated_at"] = ""

    return df


# ==========================================
# ATOMIC CSV SAVE
# ==========================================

def save_labels(df):

    path = EVALUATION_LABELS_PATH

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".csv",
            dir=path.parent,
            delete=False,
            encoding="utf-8",
        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            df.to_csv(
                temporary_file,
                index=False,
            )

            temporary_file.flush()

            os.fsync(
                temporary_file.fileno()
            )

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


# ==========================================
# BACKUP ORIGINAL LABELS
# ==========================================

def create_backup():

    backup_path = (
        EVALUATION_LABELS_PATH.parent
        / "relevance_labels.backup.csv"
    )

    if not backup_path.exists():

        shutil.copy2(
            EVALUATION_LABELS_PATH,
            backup_path,
        )


# ==========================================
# SAVE SINGLE ANNOTATION
# ==========================================

def save_annotation(
    annotation_id,
    grade,
    notes,
):

    if grade not in GRADES:
        raise ValueError(
            "Invalid relevance grade"
        )

    # Reload the latest saved data.

    df = load_labels()

    mask = (
        df["annotation_id"]
        == annotation_id
    )

    if mask.sum() != 1:
        raise ValueError(
            "Annotation ID not found or duplicated"
        )

    df.loc[
        mask,
        "relevance",
    ] = grade

    df.loc[
        mask,
        "annotator_notes",
    ] = notes

    df.loc[
        mask,
        "annotated_at",
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    save_labels(df)


# ==========================================
# PROGRESS STATISTICS
# ==========================================

def calculate_progress(df):

    total = len(df)

    completed = int(
        df["relevance"].notna().sum()
    )

    remaining = total - completed

    percentage = (
        completed / total
        if total
        else 0.0
    )

    return (
        total,
        completed,
        remaining,
        percentage,
    )


# ==========================================
# INITIALIZE APPLICATION
# ==========================================

try:

    labels = load_labels()

    create_backup()

except Exception as error:

    st.error(str(error))

    st.stop()


st.title("📊 FinResearch AI")

st.subheader(
    "Financial Evidence Annotation Studio"
)

st.caption(
    "Human relevance evaluation for SEC filing retrieval"
)

if "notice" in st.session_state:

    st.success(
        st.session_state.pop("notice")
    )


# ==========================================
# GLOBAL PROGRESS DASHBOARD
# ==========================================

total, completed, remaining, percentage = (
    calculate_progress(labels)
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total evidence",
    total,
)

col2.metric(
    "Annotated",
    completed,
)

col3.metric(
    "Remaining",
    remaining,
)

col4.metric(
    "Completion",
    f"{percentage * 100:.1f}%",
)

st.progress(percentage)


# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.header(
    "Annotation filters"
)

split = st.sidebar.selectbox(
    "Dataset split",
    [
        "development",
        "test",
        "All",
    ],
)

ticker = st.sidebar.selectbox(
    "Company",
    ["All"] + sorted(
        labels["ticker"].unique().tolist()
    ),
)

status = st.sidebar.selectbox(
    "Annotation status",
    [
        "Unlabeled",
        "Labeled",
        "All",
    ],
)

filtered = labels.copy()

if split != "All":

    filtered = filtered[
        filtered["split"] == split
    ]

if ticker != "All":

    filtered = filtered[
        filtered["ticker"] == ticker
    ]

query_options = (
    ["All"]
    + sorted(
        filtered["query_id"]
        .unique()
        .tolist()
    )
)

query_id = st.sidebar.selectbox(
    "Research question",
    query_options,
)

if query_id != "All":

    filtered = filtered[
        filtered["query_id"] == query_id
    ]

if status == "Unlabeled":

    filtered = filtered[
        filtered["relevance"].isna()
    ]

elif status == "Labeled":

    filtered = filtered[
        filtered["relevance"].notna()
    ]

filtered = filtered.reset_index(
    drop=True
)

st.sidebar.metric(
    "Matching passages",
    len(filtered),
)


# ==========================================
# ANNOTATION GUIDELINES
# ==========================================

st.sidebar.divider()

st.sidebar.subheader(
    "Relevance guidelines"
)

for grade, description in GRADES.items():

    st.sidebar.markdown(
        f"**{grade} — {description}**"
    )

    st.sidebar.caption(
        GRADE_DESCRIPTIONS[grade]
    )


# ==========================================
# PROGRESS BY COMPANY
# ==========================================

with st.expander(
    "Annotation progress by company"
):

    company_progress = (
        labels.groupby("ticker")
        .agg(
            total=("annotation_id", "count"),
            annotated=("relevance", "count"),
        )
        .reset_index()
    )

    company_progress["remaining"] = (
        company_progress["total"]
        - company_progress["annotated"]
    )

    company_progress["completion_pct"] = (
        100
        * company_progress["annotated"]
        / company_progress["total"]
    ).round(2)

    st.dataframe(
        company_progress,
        hide_index=True,
    )


# ==========================================
# ANNOTATION DISTRIBUTION
# ==========================================

with st.expander(
    "Relevance grade distribution"
):

    distribution = (
        labels["relevance"]
        .value_counts()
        .reindex(
            [0, 1, 2, 3],
            fill_value=0,
        )
    )

    distribution.index = [
        f"{grade} - {GRADES[grade]}"
        for grade in distribution.index
    ]

    st.bar_chart(distribution)


# ==========================================
# HANDLE EMPTY FILTERS
# ==========================================

if filtered.empty:

    st.info(
        "No passages match the selected filters."
    )

    st.stop()


# ==========================================
# SELECT ANNOTATION
# ==========================================

available_ids = (
    filtered["annotation_id"]
    .tolist()
)

selected_id = st.selectbox(
    "Evidence record",
    available_ids,
    key="selected_annotation",
)

row = filtered.loc[
    filtered["annotation_id"]
    == selected_id
].iloc[0]

position = available_ids.index(
    selected_id
)

st.caption(
    f"Passage {position + 1} "
    f"of {len(filtered)} matching passages"
)


# ==========================================
# RESEARCH QUESTION
# ==========================================

st.divider()

question_col, metadata_col = st.columns(
    [3, 1]
)

with question_col:

    st.subheader(
        row["query"]
    )

    st.info(
        "Expected evidence: "
        + str(row["expected_evidence"])
    )

with metadata_col:

    st.write(
        "**Query ID:**",
        row["query_id"],
    )

    st.write(
        "**Company:**",
        row["ticker"],
    )

    st.write(
        "**Category:**",
        row["category"],
    )

    st.write(
        "**Difficulty:**",
        row["difficulty"],
    )


# ==========================================
# FINANCIAL EVIDENCE
# ==========================================

st.subheader(
    "SEC filing evidence"
)

st.caption(
    f'{row["ticker"]} | '
    f'{row["form"]} | '
    f'{row["filing_date"]} | '
    f'{row["section_name"]}'
)

st.text_area(
    "Original evidence passage",
    value=str(row["text"]),
    height=350,
    disabled=True,
    key=f"evidence_{selected_id}",
)

st.link_button(
    "Open original SEC filing",
    str(row["source_url"]),
)


# ==========================================
# ANNOTATION FORM
# ==========================================

st.divider()

st.subheader(
    "Assign relevance"
)

current_grade = (
    int(row["relevance"])
    if pd.notna(row["relevance"])
    else None
)

with st.form(
    key=f"annotation_{selected_id}"
):

    grade = st.radio(
        "Relevance grade",
        options=[0, 1, 2, 3],
        index=current_grade,
        format_func=lambda value: (
            f"{value} — {GRADES[value]}"
        ),
    )

    notes = st.text_area(
        "Annotator notes (optional)",
        value=str(
            row["annotator_notes"]
        ),
        height=100,
    )

    submitted = st.form_submit_button(
        "Save annotation",
        type="primary",
    )

    if submitted:

        if grade is None:

            st.warning(
                "Select a relevance grade first."
            )

        else:

            try:

                save_annotation(
                    annotation_id=selected_id,
                    grade=grade,
                    notes=notes,
                )

                st.session_state["notice"] = (
                    f"{selected_id} saved "
                    f"with relevance {grade}."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Save failed: {error}"
                )


# ==========================================
# EXPORT ANNOTATIONS
# ==========================================

st.divider()

st.download_button(
    label="Download current annotations",
    data=labels.to_csv(index=False),
    file_name="relevance_labels.csv",
    mime="text/csv",
)

st.caption(
    "Annotations are stored locally. "
    "Use one annotation session at a time."
)
