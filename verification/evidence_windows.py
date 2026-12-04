import re

from pydantic import BaseModel, Field


class EvidenceWindow(BaseModel):

    window_id: str

    evidence_id: str

    text: str

    start: int = Field(ge=0)

    end: int = Field(ge=0)

    sentence_count: int = Field(ge=1)


BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])"
)

ABBREVIATION = re.compile(
    r"(?:\b(?:Inc|Corp|Ltd|Co|Mr|Dr|No)|"
    r"\b[A-Z](?:\.[A-Z])*)\.$"
)


def sentence_spans(text):

    spans = []

    start = 0

    for match in BOUNDARY.finditer(text):

        end = match.start()

        candidate = text[start:end]

        if ABBREVIATION.search(candidate):
            continue

        if candidate.strip():

            spans.append((start, end))

        start = match.end()

    if text[start:].strip():

        spans.append((start, len(text)))

    return spans


class FinancialEvidenceWindowExtractor:

    def __init__(
        self,
        window_size=3,
        stride=1,
    ):

        if window_size < 1:
            raise ValueError("Invalid window size")

        if not 1 <= stride <= window_size:
            raise ValueError("Invalid stride")

        self.window_size = window_size
        self.stride = stride

    def extract(self, text, evidence_id):

        if not isinstance(text, str):
            raise TypeError("Expected text string")

        spans = sentence_spans(text)

        windows = []

        for index in range(
            0,
            len(spans),
            self.stride,
        ):

            selected = spans[
                index:index + self.window_size
            ]

            start = selected[0][0]

            end = selected[-1][1]

            windows.append(
                EvidenceWindow(

                    window_id=(
                        f"{evidence_id}-W"
                        f"{len(windows) + 1:03d}"
                    ),

                    evidence_id=evidence_id,

                    text=text[start:end],

                    start=start,

                    end=end,

                    sentence_count=len(selected),
                )
            )

            if index + self.window_size >= len(spans):
                break

        return windows
