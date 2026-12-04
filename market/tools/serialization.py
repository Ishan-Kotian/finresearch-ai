import math

from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from collections.abc import Mapping

import numpy as np


def normalize_json(value):

    if isinstance(value, Enum):

        return normalize_json(value.value)

    if isinstance(value, np.generic):

        return normalize_json(value.item())

    if value is None or isinstance(
        value, (str, bool, int)
    ):

        return value

    if isinstance(value, float):

        if not math.isfinite(value):

            raise ValueError("Nonfinite numeric value")

        return value

    if isinstance(value, Decimal):

        if not value.is_finite():

            raise ValueError("Nonfinite decimal value")

        return str(value)

    if isinstance(value, (date, datetime)):

        return value.isoformat()

    if isinstance(value, Mapping):

        if not all(
            isinstance(key, str)
            for key in value
        ):

            raise TypeError("JSON keys must be strings")

        return {
            key: normalize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            normalize_json(item)
            for item in value
        ]

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )
