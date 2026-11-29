import os
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from evaluation.batch_judge import OUTPUT_DIR


LABEL_PATH = (
    OUTPUT_DIR
    / "pilot"
    / "blind_human_labels.csv"
)


GRADE_LABELS = {
    0: "0 — Irrelevant",
    1: "1 — Marginally relevant",
    2: "2 — Relevant but incomplete",
    3: "3 — Highly relevant",
}


def load_labels():

    data = pd.read_csv(
        LABEL_PATH,
        keep_default_na=False,
    )

    raw = data["human_relevance"]

    grades = pd.to_numeric(
        raw.replace("", pd.NA),
        errors="raise",
    )

    if not grades.dropna().isin(
        [0, 1, 2, 3]
    ).all():

        raise ValueError(
            "Invalid human relevance grade"
        )

    data["human_relevance"] = (
        grades.astype("Int64")
    )

    if "annotated_at" not in data.columns:

        data["annotated_at"] = ""

    return data


def save_annotation(
    annotation_id,
    grade,
    notes,
):

    data = load_labels()

    mask = (
        data["annotation_id"] == annotation_id
    )

    if mask.sum() != 1:

        raise ValueError(
            "Invalid annotation identifier"
        )

    data.loc[
        mask, "human_relevance"
    ] = grade

    data.loc[
        mask, "human_notes"
    ] = notes

    data.loc[
        mask, "annotated_at"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    temporary = LABEL_PATH.with_suffix(
        ".tmp"
    )

    data.to_csv(
        temporary,
        index=False,
    )

    os.replace(
        temporary,
        LABEL_PATH,
    )


def main():

    st.set_page_config(
        page_title="FinResearch AI Evidence Review",
        page_icon="📊",
        layout="wide",
    )

    st.title(
        "FinResearch AI — Human Evidence Review"
    )

    if not LABEL_PATH.exists():

        st.error(
            "Run evaluation.consolidate_pilot first."
        )

        st.stop()

    data = load_labels()

    total = len(data)

    completed = int(
        data["human_relevance"].notna().sum()
    )

    left, middle, right = st.columns(3)

    left.metric(
        "Total passages",
        total,
    )

    middle.metric(
        "Completed",
        completed,
    )

    right.metric(
        "Remaining",
        total - completed,
    )

    st.progress(
        completed / total if total else 0
    )

    with st.sidebar:

        st.header("Relevance rubric")

        st.markdown(
            """
            **0 — Irrelevant**

            No useful information for the question.

            **1 — Marginal**

            Related topic but little direct evidence.

            **2 — Relevant**

            Meaningful but incomplete evidence.

            **3 — Highly relevant**

            Directly and substantially answers
            the question.
            """
        )

        status = st.radio(
            "Review status",
            [
                "Unannotated",
                "Annotated",
                "All",
            ],
        )

    if status == "Unannotated":

        filtered = data[
            data["human_relevance"].isna()
        ]

    elif status == "Annotated":

        filtered = data[
            data["human_relevance"].notna()
        ]

    else:

        filtered = data

    if filtered.empty:

        st.success(
            "No passages remaining in this view."
        )

        st.stop()

    annotation_id = st.selectbox(
        "Select passage",
        filtered["annotation_id"].tolist(),
    )

    record = filtered[
        filtered["annotation_id"] == annotation_id
    ].iloc[0]

    st.subheader(
        record["query"]
    )

    st.caption(
        f"{record['ticker']} | "
        f"{record['form']} | "
        f"{record['filing_date']} | "
        f"{record['section_name']}"
    )

    st.markdown("### Financial evidence")

    st.text(
        record["text"]
    )

    st.link_button(
        "View SEC source",
        record["source_url"],
    )

    current_grade = (
        int(record["human_relevance"])
        if pd.notna(record["human_relevance"])
        else None
    )

    with st.form(
        key=f"form_{annotation_id}"
    ):

        grade = st.radio(
            "Assign relevance grade",
            options=[0, 1, 2, 3],
            format_func=lambda value: (
                GRADE_LABELS[value]
            ),
            index=current_grade,
        )

        notes = st.text_area(
            "Annotation notes",
            value=record["human_notes"],
        )

        submitted = st.form_submit_button(
            "Save annotation",
            type="primary",
        )

        if submitted:

            if grade is None:

                st.error(
                    "Select a relevance grade."
                )

            else:

                save_annotation(
                    annotation_id,
                    grade,
                    notes,
                )

                st.rerun()


if __name__ == "__main__":

    main()
