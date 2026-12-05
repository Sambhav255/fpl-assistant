"""Portable inference for next-gameweek points from deadline-available features."""

import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

ASSETS = Path(__file__).with_name("assets")
STANDARD_FITS = (
    "calibrated",
    "enriched",
    "extra_trees",
    "hist_gradient",
    "lightgbm",
    "catboost",
    "catboost_recency",
)
FEATURES = [
    "official",
    "season_points",
    "minutes",
    "starts",
    "chance_value",
    "defcon",
    "saves",
    "form",
    "penalty_taker",
    "set_piece_taker",
    "goalkeeper",
    "defender",
    "midfielder",
]


def features(elements, event):
    if event <= 1:
        raise ValueError("Deadline fits need at least one elapsed gameweek")
    weeks = event - 1
    matrix = []
    for p in elements:
        try:
            pos = p["element_type"]
            matrix.append(
                [
                    float(p["ep_next"]),
                    p["total_points"] / weeks,
                    p["minutes"] / weeks,
                    p["starts"] / weeks,
                    (
                        float(p["expected_goals"]) * {1: 6, 2: 6, 3: 5, 4: 4}[pos]
                        + 3 * float(p["expected_assists"])
                    )
                    / weeks,
                    p["defensive_contribution"] / weeks,
                    p["saves"] / weeks,
                    float(p["form"]),
                    p["penalties_order"] == 1,
                    p["corners_and_indirect_freekicks_order"] == 1,
                    pos == 1,
                    pos == 2,
                    pos == 3,
                ]
            )
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(
                f"Missing or invalid deadline features for player {p.get('id', 'unknown')}"
            ) from exc
    result = np.asarray(matrix, dtype=float)
    if not len(result) or not np.isfinite(result).all():
        raise ValueError("Missing or nonfinite deadline features")
    return result


def forest_predict(model, values):
    # All exported trees have numeric <= splits and finite input features.
    output = np.full(len(values), model["bias"], dtype=float)
    for tree in model["trees"]:
        for i, row in enumerate(values):
            node = tree
            while isinstance(node, list):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            output[i] += node
    return output


def predict(matrix, assets=ASSETS):
    weights = json.loads((assets / "fits.json").read_text())
    if weights["features"] != FEATURES:
        raise ValueError("Forecast weights require a different feature schema")
    predictions = {}
    for name, model in weights["ridge"].items():
        coef = np.asarray(model["coef"])
        predictions[name] = matrix[:, : len(coef)] @ coef + model["intercept"]
    for name, model in weights["forests"].items():
        inputs = matrix.astype(np.float32) if name == "extra_trees" else matrix
        predictions[name] = forest_predict(model, inputs)
    for name in ("catboost", "catboost_recency"):
        fitted = CatBoostRegressor()
        fitted.load_model(str(assets / (name + ".json")), format="json")
        predictions[name] = fitted.predict(matrix, thread_count=1)
    predictions["equal_mean"] = np.mean([predictions[name] for name in STANDARD_FITS], axis=0)
    return predictions


def position_ridge(matrix):
    """Apply the chronological research fit using the portable deadline columns."""
    fit = json.loads((ASSETS / "position_ridge.json").read_text())
    base = matrix[:, [0, 1, 2, 7]].copy()
    base[:, 2] /= 90
    roles = matrix[:, 10:13]
    x = np.column_stack([base, roles, *(base * role[:, None] for role in roles.T)])
    return ((x - fit["mean"]) / fit["scale"]) @ fit["coefficients"] + fit["intercept"]


def expanded_refit(matrix):
    """Apply the expanded ridge refit through finalized GW13."""
    fit = json.loads((ASSETS / "expanded_refit.json").read_text())
    if fit["features"] != FEATURES:
        raise ValueError("Expanded refit requires a different feature schema")
    return matrix @ fit["coef"] + fit["intercept"]
