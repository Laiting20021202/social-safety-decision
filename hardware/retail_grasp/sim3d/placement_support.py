"""RGB outline diagnostics for unloading a pouch onto its registered backing.

This is a pose/model consistency check, not a force/contact sensor or a route
clearance certificate. The 96.5th percentile is the same support statistic used
by the pinned rollout's brace_before_open. Positive gap means still in front
of the backing. Never feed simulator body state or current depth into it.
"""

import numpy as np

SUPPORT_QUANTILE = 0.965
MAX_BACKING_GAP_M = 0.003


def backing_report(outline, normal, offset):
    outline, normal = np.asarray(outline, float), np.asarray(normal, float)
    if (
        outline.ndim != 2
        or outline.shape[1] != 3
        or len(outline) < 8
        or normal.shape != (3,)
        or not np.isfinite(outline).all()
        or not np.isfinite(normal).all()
        or not np.isfinite(offset)
        or not np.isclose(np.linalg.norm(normal), 1.0, atol=0.005)
    ):
        raise ValueError("Incomplete metric RGB outline or support plane")
    signed = outline @ normal - float(offset)
    gap = -float(np.quantile(signed, SUPPORT_QUANTILE))
    return {
        "method": "rgb_model_backing_gap",
        "quantile": SUPPORT_QUANTILE,
        "backing_gap_m": gap,
        "closest_gap_m": -float(signed.max()),
        "maximum_gap_m": MAX_BACKING_GAP_M,
        "backing_ready": bool(gap <= MAX_BACKING_GAP_M),
        "contact_claim": False,
        "route_clearance_claim": False,
    }
