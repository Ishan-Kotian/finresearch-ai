"""Web page for asking one research question.

    python -m streamlit run apps/research_page.py --server.address 127.0.0.1
"""

import sys
from datetime import date
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

# Streamlit puts apps/ on the import path, not the project root.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents.graphs.supervisor import ResearchSupervisor  # noqa: E402
from agents.settings import AGENT_SUPPORTED_TICKERS  # noqa: E402
from agents.supervisor_charts import render_svg  # noqa: E402
from agents.supervisor_html import render_html  # noqa: E402
from agents.supervisor_schemas import (  # noqa: E402
    SupervisorRequest,
    SupervisorStatus,
)
from research.entities import COMPANY_NAMES  # noqa: E402


STATUS_MESSAGES = {
    SupervisorStatus.PARTIAL: (
        "Some specialists returned nothing. See “Gaps and warnings”."
    ),
    SupervisorStatus.UNAVAILABLE: (
        "No evidence was found. Check that the local data has been built."
    ),
}


@st.cache_resource(show_spinner=False)
def get_supervisor():
    # Keeps loaded data and models between questions.
    return ResearchSupervisor()


st.set_page_config(page_title="FinResearch AI", layout="wide")
st.title("FinResearch AI")
st.write(
    "Ask about Apple, AMD, Alphabet, Microsoft or NVIDIA. Every figure in "
    "the report links to a filing or names the dataset it came from."
)

with st.form("question"):
    question = st.text_input(
        "Question",
        placeholder="How did AMD and NVDA differ in gross margin and risk?",
        max_chars=2000,
    )
    left, middle, right = st.columns(3)
    tickers = left.multiselect(
        "Companies",
        AGENT_SUPPORTED_TICKERS,
        format_func=lambda ticker: f"{COMPANY_NAMES[ticker]} ({ticker})",
        help="Leave empty to use the companies named in the question.",
    )
    as_of = middle.date_input(
        "Use nothing published after",
        value=date.today(),
        max_value=date.today(),
    )
    deep = right.checkbox(
        "Read SEC filings",
        help="Uses the local model, so it takes longer.",
    )
    summarize = right.checkbox(
        "Write a summary",
        help="A local model writes it from the checked findings.",
    )
    submitted = st.form_submit_button("Research", type="primary")

if submitted:
    st.session_state.pop("response", None)
    try:
        request = SupervisorRequest(
            question=question,
            tickers=tickers,
            as_of=as_of,
            mode="deep" if deep else "fast",
            summarize=summarize,
        )
    except ValidationError:
        st.error("Type a question of at least three characters.")
    else:
        with st.status("Researching", expanded=True) as progress:
            st.session_state["response"] = get_supervisor().research(
                request, on_event=lambda line: st.text(line)
            )
            progress.update(
                label="Done", state="complete", expanded=False
            )

response = st.session_state.get("response")
if response is not None:
    if response.status in {
        SupervisorStatus.BLOCKED,
        SupervisorStatus.CLARIFICATION_REQUIRED,
    }:
        st.warning(response.message)
    else:
        if response.status in STATUS_MESSAGES:
            st.info(STATUS_MESSAGES[response.status])

        name = f"finresearch_{response.request.as_of}"
        buttons = st.columns([1, 1, 4])
        buttons[0].download_button(
            "Download report", render_html(response), f"{name}.html", "text/html"
        )
        buttons[1].download_button(
            "Download data",
            response.model_dump_json(indent=2),
            f"{name}.json",
            "application/json",
        )
        for chart in response.charts:
            st.image(render_svg(chart))
        st.markdown(response.report)
        with st.expander("What each specialist did"):
            st.dataframe(
                [
                    {
                        "Specialist": item.task.agent.value,
                        "Asked": item.task.question,
                        "Result": item.status.value,
                        "Findings": len(item.findings),
                        "Time (ms)": round(item.latency_ms),
                    }
                    for item in response.outcomes
                ],
                hide_index=True,
            )
