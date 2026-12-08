"""Error metrics for scalar SPY return forecasts."""

import numpy as np


def scoring(errors: np.ndarray) -> dict:
    if not len(errors):
        return {"n": 0, "mae_pct": None, "rmse_pct": None}
    return {
        "n": len(errors),
        "mae_pct": float(np.mean(np.abs(errors))),
        "rmse_pct": float(np.sqrt(np.mean(errors ** 2))),
    }


def metrics(actual: np.ndarray, predicted: np.ndarray, fomc: np.ndarray) -> dict:
    errors = actual - predicted
    return {
        "all": scoring(errors),
        "fomc": scoring(errors[fomc]),
        "non_fomc": scoring(errors[~fomc]),
    }
