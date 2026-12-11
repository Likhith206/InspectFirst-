"""Isotonic probability calibration exported as JSON and applied via numpy.interp."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def fit_isotonic_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit isotonic regression on validation predictions and return JSON-serializable thresholds."""
    from sklearn.isotonic import IsotonicRegression

    x = np.asarray(raw_probs, dtype=float)
    y = np.asarray(y_true, dtype=float)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x, y)

    x_thresh = [float(v) for v in iso.X_thresholds_]
    y_thresh = [float(v) for v in iso.y_thresholds_]
    if len(x_thresh) < 2:
        val = float(y.mean()) if len(y) else 0.5
        x_thresh = [0.0, 1.0]
        y_thresh = [val, val]

    return {
        "method": "isotonic",
        "y_min": 0.0,
        "y_max": 1.0,
        "X_thresholds_": x_thresh,
        "y_thresholds_": y_thresh,
    }


def apply_calibrator(raw_probs: np.ndarray | list[float], calibrator: dict[str, Any]) -> np.ndarray:
    """Apply an exported JSON isotonic calibrator using numpy.interp."""
    x = np.asarray(raw_probs, dtype=float)
    xp = np.asarray(calibrator["X_thresholds_"], dtype=float)
    fp = np.asarray(calibrator["y_thresholds_"], dtype=float)
    y_min = float(calibrator.get("y_min", 0.0))
    y_max = float(calibrator.get("y_max", 1.0))
    calibrated = np.interp(x, xp, fp)
    return np.clip(calibrated, y_min, y_max)


def save_calibrator(calibrator: dict[str, Any], path: Path) -> None:
    """Write calibrator thresholds JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibrator, indent=2), encoding="utf-8")


def load_calibrator(path: Path) -> dict[str, Any]:
    """Load calibrator thresholds JSON from disk."""
    return json.loads(path.read_text(encoding="utf-8"))
