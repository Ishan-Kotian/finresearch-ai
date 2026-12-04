import json
import os

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(
    "data/evaluation/verification_annotations"
)

HUMAN_PATH = ROOT / "human_annotations.csv"

AI_PATH = ROOT / "ai_annotations.jsonl"

LABELS = [
    "supported",
    "contradicted",
    "insufficient_evidence",
]


st.set_page_config(
    page_title="FinResearch AI Annotation Review",
    layout="wide",
)

st.title("FinResearch AI")
st.subheader("Financial Evidence Annotation Review")


human = pd.read_csv(
    HUMAN_PATH,
    dtype=str,
    keep_default_na=False,
)

ai = {}

if AI_PATH.exists():

    for line in AI_PATH.read_text().splitlines():

        if line.strip():

            row = json.loads(line)

            ai[row["example_id"]] = row


development = human[
    human["split"] == "development"
]

completed = development[
    development["human_label"].str.strip() != ""
]

total = len(development)

pending = development[
    development["human_label"].str.strip() == ""
]

col1, col2, col3 = st.columns(3)

col1.metric("Development examples", total)

col2.metric("Human reviewed", len(completed))

col3.metric("Remaining", len(pending))

st.progress(
    len(completed) / total if total else 0.0
)

if pending.empty:

    st.success("Development annotations completed.")

    st.code(
        "python -m evaluation.verification_leaderboard"
    )

    st.stop()


eid = st.selectbox(
    "Select an unlabeled example",
    pending["example_id"].tolist(),
)

row = pending[
    pending["example_id"] == eid
].iloc[0]

suggestion = ai.get(eid)

st.caption(f"Company: {row['ticker']}")

st.write("Research question:", row["question"])

st.subheader("Financial claim")

st.info(row["claim"])

st.subheader("Original SEC evidence")

st.text_area(
    "Evidence",
    value=row["evidence_text"],
    height=300,
    disabled=True,
    key=f"evidence_{eid}",
)

st.write("Source:", row["source_url"])


st.subheader("Independent human assessment")

label = st.radio(
    "Select your label",
    LABELS,
    index=None,
    key=f"label_{eid}",
)

reason = st.text_area(
    "Explain your decision",
    key=f"reason_{eid}",
)


if suggestion:

    with st.expander(
        "Reveal provisional AI suggestion"
    ):

        st.write(
            "Suggested label:",
            suggestion["ai_label"],
        )

        st.write(
            "AI explanation:",
            suggestion["ai_reason"],
        )

        st.write(
            "Evidence quotation:",
            suggestion["ai_evidence_quote"],
        )

        st.caption(
            "Self-reported confidence: "
            f"{suggestion['ai_confidence']:.2%}"
        )


annotator = st.text_input(
    "Annotator ID",
    value="human_01",
)

confirmed = st.checkbox(
    "I reviewed the original evidence and confirm my label.",
    key=f"confirmed_{eid}",
)


if st.button(
    "Save reviewed annotation",
    type="primary",
):

    if not label or not reason.strip():

        st.error(
            "Select a label and provide a reason."
        )

    elif not confirmed or not annotator.strip():

        st.error(
            "Human review confirmation is required."
        )

    else:

        latest = pd.read_csv(
            HUMAN_PATH,
            dtype=str,
            keep_default_na=False,
        )

        mask = latest["example_id"] == eid

        if mask.sum() != 1:

            st.error("Annotation ID integrity failure.")

            st.stop()

        if latest.loc[mask, "human_label"].iloc[0].strip():

            st.error("This example was already reviewed.")

            st.stop()

        latest.loc[mask, "human_label"] = label

        latest.loc[mask, "annotation_reason"] = (
            reason.strip()
        )

        latest.loc[mask, "annotator"] = (
            annotator.strip()
        )

        temporary = HUMAN_PATH.with_suffix(".tmp")

        latest.to_csv(
            temporary,
            index=False,
        )

        os.replace(
            temporary,
            HUMAN_PATH,
        )

        st.rerun()
