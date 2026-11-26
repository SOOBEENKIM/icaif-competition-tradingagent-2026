"""Pure validation for the adapter fixture; no investment model behavior."""

import math
from numbers import Real


def validate_weights(values):
    """Return whether values are 31 finite, nonnegative reals totaling one.

    Booleans and strings are rejected, including numeric-looking strings.
    Invalid inputs return False without propagating ordinary exceptions.
    """
    try:
        if isinstance(values, (str, bytes, bytearray)):
            return False

        weights = []
        for value in values:
            if len(weights) == 31:
                return False
            if isinstance(value, bool) or not isinstance(value, Real):
                return False
            if value < 0 or not math.isfinite(value):
                return False
            weights.append(float(value))

        return len(weights) == 31 and math.isclose(
            math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-8
        )
    except Exception:
        return False
