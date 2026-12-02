"""Validate a request before anything is written or queued."""
import math


class ValidationError(ValueError):
    pass


def validate(payload, n_features):
    """Return (id, features, label) or raise ValidationError."""
    if not isinstance(payload, dict):
        raise ValidationError("payload must be an object")
    rid = payload.get("id")
    if not isinstance(rid, str) or not rid or len(rid) > 64:
        raise ValidationError("id must be a non-empty string of at most 64 characters")
    x = payload.get("x")
    if not isinstance(x, list) or len(x) != n_features:
        raise ValidationError(f"x must be a list of {n_features} numbers")
    clean = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v) or abs(v) > 1e6:
            raise ValidationError("x values must be finite numbers within +/-1e6")
        clean.append(float(v))
    y = payload.get("y")
    if isinstance(y, bool) or y not in (0, 1):
        raise ValidationError("y must be 0 or 1")
    return rid, clean, int(y)
